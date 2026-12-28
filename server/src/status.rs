//! The server's status for the desktop app, which GET /v1/status answers: every
//! served model's object with its kind and its live status, the control's
//! status, and the windows that the app's figures and charts span.

use serde_json::{Value, json};

use eremite_core::view::samples::Windows;

/// Keep this many recent expert routes per decoding request in the status response.
pub const EXPERT_HISTORY_TOKENS: usize = 12;

/// What a served model does, as GET /v1/status names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    /// It answers the chat endpoints with text.
    Chat,
    /// It answers questions with decisions, and generates no text.
    Decision,
    /// It generates and edits images.
    Image,
    /// It generates videos with sound.
    Video,
    /// It transcribes and translates audio.
    Transcription,
}

impl ModelKind {
    /// Returns the kind's name in GET /v1/status.
    pub fn name(self) -> &'static str {
        match self {
            ModelKind::Chat => "chat",
            ModelKind::Decision => "decision",
            ModelKind::Image => "image",
            ModelKind::Video => "video",
            ModelKind::Transcription => "transcription",
        }
    }
}

/// Returns the JSON of GET /v1/status. `started` is when the server started,
/// in seconds since the Unix epoch. `windows` are the seconds that the
/// figures and the charts span; the status adds the seconds between two
/// samples of the charts. `control` is the control's status, and `models`
/// the served models' objects in their configured order.
pub fn build_server_status(
    started: u64,
    windows: &Windows,
    control: Value,
    models: Vec<Value>,
) -> Value {
    json!({
        "object": "server.status",
        "started": started,
        "windows": {"now": windows.now, "recent": windows.recent, "history": windows.history},
        "sample_seconds": windows.sample_seconds(),
        "control": control,
        "models": models,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The status holds the server's start, its windows with the seconds
    /// between two samples, the control's status, and the models in order.
    #[test]
    fn a_server_status_holds_its_windows_control_and_models() {
        let windows = Windows {
            now: 5.0,
            recent: 60.0,
            history: 90.0,
        };
        let models = vec![json!({"id": "first"}), json!({"id": "second"})];
        let status =
            build_server_status(1_700_000_000, &windows, json!({"state": "running"}), models);
        assert_eq!(status["object"], "server.status");
        assert_eq!(status["started"], 1_700_000_000);
        assert_eq!(status["windows"]["now"], 5.0);
        assert_eq!(status["windows"]["recent"], 60.0);
        assert_eq!(status["windows"]["history"], 90.0);
        assert_eq!(status["sample_seconds"], windows.sample_seconds());
        assert_eq!(status["control"]["state"], "running");
        assert_eq!(status["models"][0]["id"], "first");
        assert_eq!(status["models"][1]["id"], "second");
    }
}
