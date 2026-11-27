//! The reading of the server's status: a thread asks GET /v1/status once a
//! sample of the history charts, as the terminal UI does, and sends each
//! answer, or the reason it got none, to the window.

use std::thread;
use std::time::{Duration, Instant};

use eremite_status_view::status::{Activity, ModelStatus};
use futures::channel::mpsc::{UnboundedReceiver, UnboundedSender, unbounded};
use serde::Deserialize;

use crate::settings::ServerSettings;

/// The columns of the history charts, as the terminal UI draws them. Until
/// the server answers with its own sample time, the history window over them
/// is the time between two readings.
const CHART_COLUMNS: f64 = 120.0;

/// A served model, as the server's status gives it.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct ServedModel {
    /// The name that requests give in `model`.
    pub id: String,
    /// What the model does: chat, decision, image, video or transcription.
    pub kind: String,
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

/// What one ask for the server's status gave.
pub enum Reading {
    /// The server answered `status`, `at` seconds after the feed started.
    Status {
        /// The seconds since the feed started, when the answer came.
        at: f64,
        /// The answer.
        status: Box<ServerStatus>,
    },
    /// The server gave no answer, for this reason.
    Unreachable(String),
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
    let mut sample = Duration::from_secs_f64(settings.history_window / CHART_COLUMNS);
    let mut next = Instant::now();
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
            Err(reason) => Reading::Unreachable(reason),
        };
        if sender.unbounded_send(reading).is_err() {
            return;
        }
        next = (next + sample).max(Instant::now());
        thread::sleep(next.saturating_duration_since(Instant::now()));
    }
}

/// Returns the server's status, or why it gave none.
fn ask_status(agent: &ureq::Agent, settings: &ServerSettings) -> Result<ServerStatus, String> {
    let mut request = agent.get(format!("{}/v1/status", settings.base_url));
    if let Some(key) = &settings.key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let mut response = request.call().map_err(|error| error.to_string())?;
    let body = response
        .body_mut()
        .read_to_string()
        .map_err(|error| error.to_string())?;
    serde_json::from_str(&body).map_err(|error| format!("cannot read the status: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A status answer gives its models with their kinds and statuses, and
    /// the counts of running and waiting requests.
    #[test]
    fn a_status_answer_gives_its_models_and_requests() {
        let answer = r#"{
            "object": "server.status", "started": 1700000000,
            "windows": {"now": 5, "recent": 60, "history": 60}, "sample_seconds": 0.5,
            "control": {"state": "running"},
            "models": [
                {"id": "first", "kind": "chat", "status": {"loaded": true, "phase": "decode",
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
        assert_eq!(status.models[1].kind, "image");
        assert!(status.models[0].status.loaded);
        assert_eq!(status.count_requests(Activity::Waiting, false), 1);
        assert_eq!(status.count_requests(Activity::Waiting, true), 1);
    }
}
