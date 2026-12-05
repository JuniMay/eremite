//! The reading of the server's status and log: a thread asks GET /v1/status
//! once a sample of the history charts, as the terminal UI does, then
//! GET /v1/log for the log lines that it has not read, and sends each answer,
//! or the reason it got none, to the window.

use std::thread;
use std::time::{Duration, Instant};

use eremite_status_view::samples::CHART_COLUMNS;
use eremite_status_view::session::SessionText;
use eremite_status_view::status::{Activity, ModelStatus};
use futures::channel::mpsc::{UnboundedReceiver, UnboundedSender, unbounded};
use serde::Deserialize;

use crate::settings::ServerSettings;

/// What a served model does, as the server's status names it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// It answers the chat endpoints with text.
    #[default]
    Chat,
    /// It answers questions with decisions, and generates no text.
    Decision,
    /// It generates and edits images.
    Image,
    /// It generates videos with sound.
    Video,
    /// It transcribes and translates audio.
    Transcription,
    /// A kind that this app does not know.
    #[serde(other)]
    Other,
}

impl Kind {
    /// Returns whether a model of this kind works in jobs, which the Models
    /// tab shows, rather than in sessions.
    pub fn makes_jobs(self) -> bool {
        matches!(self, Kind::Image | Kind::Video | Kind::Transcription)
    }
}

/// A served model, as the server's status gives it.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct ServedModel {
    /// The name that requests give in `model`.
    pub id: String,
    /// What the model does.
    pub kind: Kind,
    /// The model's configured context window in tokens, when reported.
    pub context_length: usize,
    /// The checkpoint's folder, as the model's entry in the models file
    /// gives it.
    pub folder: String,
    /// The keys that the model's entry takes.
    pub settings: Vec<String>,
    /// The most draft-head proposals per pass that the model supports, or 0
    /// when unreported or without a draft head.
    pub max_drafts: usize,
    /// What the model does now.
    pub status: ModelStatus,
}

/// The yield and resume control, as the server's status gives it.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Control {
    /// running, yielding, yielded or resuming.
    pub state: String,
}

/// The seconds that the figures and the charts span.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Windows {
    /// The seconds that the "now" figures average.
    pub now: f64,
    /// The seconds that the "recent" figures average.
    pub recent: f64,
    /// The seconds that the history charts span.
    pub history: f64,
}

/// The server's answer to GET /v1/status.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct ServerStatus {
    /// When the server started, in seconds since the Unix epoch.
    pub started: u64,
    /// The seconds that the figures and the charts span.
    pub windows: Windows,
    /// The seconds between two samples of the history charts.
    pub sample_seconds: f64,
    /// The yield and resume control.
    pub control: Control,
    /// The served models, in their configured order.
    pub models: Vec<ServedModel>,
}

impl ServerStatus {
    /// Returns how many of the models' requests have `activity` when `wanted`,
    /// or any other activity when not.
    pub fn count_requests(&self, activity: Activity, wanted: bool) -> usize {
        self.models
            .iter()
            .flat_map(|model| &model.status.requests)
            .filter(|request| (request.status == activity) == wanted)
            .count()
    }
}

/// A line of the server's log, as GET /v1/log gives it.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct LogLine {
    /// The time of day when it was logged.
    pub time: String,
    /// The id of the model that it is about, or None for a line about no
    /// model.
    pub model: Option<String>,
    /// Its text.
    pub text: String,
}

/// The server's answer to GET /v1/log.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct LogAnswer {
    /// The lines logged since the server started.
    logged: u64,
    /// How many of its newest lines the server keeps.
    kept: usize,
    /// The lines after those that the ask had seen, the oldest first.
    lines: Vec<LogLine>,
}

/// What one ask of the server gave.
pub enum Reading {
    /// The server answered `status`, `at` seconds after the feed started.
    Status {
        /// The seconds since the feed started, when the answer came.
        at: f64,
        /// The answer.
        status: Box<ServerStatus>,
    },
    /// The server gave new log lines.
    Log {
        /// The new lines, the oldest first.
        lines: Vec<LogLine>,
        /// How many of its newest lines the server keeps.
        kept: usize,
        /// Whether the lines start the log afresh: the server started again
        /// since the last lines, or the feed is new, so that the lines kept
        /// before belong to an earlier run or to another feed.
        restarted: bool,
    },
    /// The server gave no answer.
    Unreachable(Failure),
}

/// Why an ask of the server got no answer.
#[derive(Clone, Debug, PartialEq)]
pub struct Failure {
    /// What went wrong.
    pub reason: String,
    /// Whether nothing listens at the server's address, as when the server
    /// does not run.
    pub refused: bool,
}

impl Failure {
    /// Returns the failure of an answer that came but could not be read, for
    /// `reason`.
    fn unreadable(reason: String) -> Failure {
        Failure {
            reason,
            refused: false,
        }
    }
}

/// Returns whether `error` says that nothing listens at the server's address.
fn is_refused(error: &ureq::Error) -> bool {
    match error {
        ureq::Error::ConnectionFailed => true,
        ureq::Error::Io(io) => io.kind() == std::io::ErrorKind::ConnectionRefused,
        _ => false,
    }
}

/// Starts the thread that reads the server's status, and returns its readings
/// as they come. The thread ends once the receiver is dropped.
pub fn start_feed(settings: ServerSettings) -> UnboundedReceiver<Reading> {
    let (sender, receiver) = unbounded();
    thread::Builder::new()
        .name("status-feed".into())
        .spawn(move || read_statuses(settings, sender))
        .expect("the feed's thread starts");
    receiver
}

/// Asks for the server's status once a sample, and sends each reading, until
/// the window takes no more.
fn read_statuses(settings: ServerSettings, sender: UnboundedSender<Reading>) {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(settings.request_timeout))
        .build()
        .into();
    let started = Instant::now();
    // Until the server answers with its own sample time, a sample is the
    // history window over the charts' columns.
    let mut sample = Duration::from_secs_f64(settings.history_window / CHART_COLUMNS as f64);
    let mut next = Instant::now();
    // The log lines that the feed has seen, of those logged since the
    // server's start, and whether it has asked for any yet.
    let mut seen = 0;
    let mut first_log = true;
    loop {
        let reading = match ask_status(&agent, &settings) {
            Ok(status) => {
                if status.sample_seconds > 0.0 {
                    sample = Duration::from_secs_f64(status.sample_seconds);
                }
                Reading::Status {
                    at: started.elapsed().as_secs_f64(),
                    status: Box::new(status),
                }
            }
            Err(failure) => Reading::Unreachable(failure),
        };
        let answered = matches!(reading, Reading::Status { .. });
        if sender.unbounded_send(reading).is_err() {
            return;
        }
        if answered && let Ok(answer) = ask_log(&agent, &settings, seen) {
            let restarted = starts_log_afresh(first_log, answer.logged, seen);
            first_log = false;
            seen = answer.logged;
            if restarted || !answer.lines.is_empty() {
                let log = Reading::Log {
                    lines: answer.lines,
                    kept: answer.kept,
                    restarted,
                };
                if sender.unbounded_send(log).is_err() {
                    return;
                }
            }
        }
        next = (next + sample).max(Instant::now());
        thread::sleep(next.saturating_duration_since(Instant::now()));
    }
}

/// Returns whether a log answer starts the window's log afresh: the feed's
/// first, when `first`, as of a feed that took another's place; or one that
/// counts `logged` lines since the server's start, fewer than the `seen`
/// before it, of a server that started again.
fn starts_log_afresh(first: bool, logged: u64, seen: u64) -> bool {
    first || logged < seen
}

/// Returns the server's status, or why it gave none.
fn ask_status(agent: &ureq::Agent, settings: &ServerSettings) -> Result<ServerStatus, Failure> {
    let body = send(
        agent.get(format!("{}/v1/status", settings.base_url)),
        settings,
    )?;
    serde_json::from_str(&body)
        .map_err(|error| Failure::unreadable(format!("cannot read the status: {error}")))
}

/// Returns the server's log lines after the first `seen` since its start, or
/// why it gave none.
fn ask_log(
    agent: &ureq::Agent,
    settings: &ServerSettings,
    seen: u64,
) -> Result<LogAnswer, Failure> {
    let url = format!("{}/v1/log?after={seen}", settings.base_url);
    let body = send(agent.get(url), settings)?;
    serde_json::from_str(&body)
        .map_err(|error| Failure::unreadable(format!("cannot read the log: {error}")))
}

/// Asks the server of `settings` to stop: POST /v1/control/stop.
pub fn ask_to_stop(settings: &ServerSettings) -> Result<(), String> {
    let mut request = make_agent(settings).post(format!("{}/v1/control/stop", settings.base_url));
    if let Some(key) = &settings.key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    request
        .send_empty()
        .map(|_| ())
        .map_err(|error| error.to_string())
}

/// Returns a new agent for one request to the server of `settings`, which
/// ends within the request's time.
fn make_agent(settings: &ServerSettings) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(settings.request_timeout))
        .build()
        .into()
}

/// Sends `request` to the server of `settings`, with its key, and returns the
/// answer's body.
fn send(
    mut request: ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    settings: &ServerSettings,
) -> Result<String, Failure> {
    if let Some(key) = &settings.key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let mut response = request.call().map_err(|error| Failure {
        refused: is_refused(&error),
        reason: error.to_string(),
    })?;
    response
        .body_mut()
        .read_to_string()
        .map_err(|error| Failure::unreadable(error.to_string()))
}

/// Asks the server of `settings` for the text of session `session` of the
/// model `model`: GET /v1/models/{model}/sessions/{session}.
pub fn ask_session_text(
    settings: &ServerSettings,
    model: &str,
    session: u64,
) -> Result<SessionText, String> {
    let url = format!("{}/v1/models/{model}/sessions/{session}", settings.base_url);
    let body = send(make_agent(settings).get(url), settings).map_err(|failure| failure.reason)?;
    serde_json::from_str(&body).map_err(|error| format!("cannot read the session: {error}"))
}

/// Asks the server of `settings` to delete the state of session `session` of
/// the model `model`: DELETE /v1/models/{model}/sessions/{session}.
pub fn ask_to_delete_session(
    settings: &ServerSettings,
    model: &str,
    session: u64,
) -> Result<(), String> {
    let url = format!("{}/v1/models/{model}/sessions/{session}", settings.base_url);
    send(make_agent(settings).delete(url), settings)
        .map(|_| ())
        .map_err(|failure| failure.reason)
}

/// Asks the server of `settings` to unload the state of session `session` of
/// the model `model` to the SSD: POST
/// /v1/models/{model}/sessions/{session}/unload.
pub fn ask_to_unload_session(
    settings: &ServerSettings,
    model: &str,
    session: u64,
) -> Result<(), String> {
    let url = format!(
        "{}/v1/models/{model}/sessions/{session}/unload",
        settings.base_url
    );
    let mut request = make_agent(settings).post(url);
    if let Some(key) = &settings.key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    request
        .send_empty()
        .map(|_| ())
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A log answer starts the log afresh when it is a feed's first, as of a
    /// feed that took another's place, or counts fewer lines than the feed
    /// saw, after the server started again; else it adds to the log.
    #[test]
    fn a_new_feed_or_a_new_start_starts_the_log_afresh() {
        assert!(starts_log_afresh(true, 40, 0), "a new feed");
        assert!(starts_log_afresh(false, 3, 40), "a new start");
        assert!(!starts_log_afresh(false, 41, 40), "more lines");
    }

    /// A status answer gives its models with their kinds and statuses, and
    /// the counts of running and waiting requests.
    #[test]
    fn a_status_answer_gives_its_models_and_requests() {
        let answer = r#"{
            "object": "server.status", "started": 1700000000,
            "windows": {"now": 5, "recent": 60, "history": 60}, "sample_seconds": 0.5,
            "control": {"state": "running"},
            "models": [
                {"id": "first", "kind": "chat", "folder": "/m/first",
                    "settings": ["model", "id", "draft"],
                    "max_drafts": 5,
                    "status": {"loaded": true, "phase": "decode",
                    "requests": [{"request": 12, "status": "decoding"},
                                 {"request": 14, "status": "waiting"}]}},
                {"id": "second", "kind": "image", "status": {"loaded": false}}
            ]
        }"#;
        let status: ServerStatus = serde_json::from_str(answer).unwrap();
        assert_eq!(status.started, 1_700_000_000);
        assert_eq!(status.sample_seconds, 0.5);
        assert_eq!(status.windows.history, 60.0);
        assert_eq!(status.control.state, "running");
        assert_eq!(status.models.len(), 2);
        assert_eq!(status.models[0].folder, "/m/first");
        assert_eq!(status.models[0].settings, ["model", "id", "draft"]);
        assert_eq!(status.models[0].max_drafts, 5);
        assert_eq!(status.models[1].max_drafts, 0);
        assert_eq!(status.models[1].kind, Kind::Image);
        assert!(Kind::Image.makes_jobs() && !Kind::Chat.makes_jobs());
        assert!(status.models[0].status.loaded);
        assert_eq!(status.count_requests(Activity::Waiting, false), 1);
        assert_eq!(status.count_requests(Activity::Waiting, true), 1);
    }
}
