//! Sample data and local responses for unit tests and the isolated replay target.
use super::*;
use eremite_core::view::session::{Message, Part, SessionText};
use settings::{rows, valid_value};

/// Sample metrics belong only to test runners.
#[derive(Deserialize)]
pub(super) struct Samples {
    /// Offline time series.
    pub(super) series: Vec<Vec<f32>>,
    /// Request fixtures.
    pub(super) requests: Vec<monitor::RequestRow>,
    /// Log fixtures.
    pub(super) log: Vec<[String; 3]>,
    /// Simulated route sampling parameters.
    pub(super) experts: experts::Simulation,
    /// Illustrative memory budget in GiB, separate from the host machine.
    pub(super) allocation: memory::Allocation,
    /// Number of extra model names for the optional overflow demonstration.
    pub(super) sample_tabs: usize,
    /// Example running models.
    pub(super) models: Vec<String>,
}

/// Read test data independently from the application's layout.
pub(super) fn samples() -> &'static Samples {
    static SAMPLES: OnceLock<Samples> = OnceLock::new();
    SAMPLES.get_or_init(|| {
        serde_json::from_str(include_str!("../assets/samples.json")).expect("test samples")
    })
}

impl Desktop {
    /// Validate form edits and update only the in-memory fixture inventory.
    pub(super) fn simulate_restart(&mut self, cx: &mut Context<Self>) {
        for (path, field) in &self.forms.fields {
            if let Some(row) = rows()
                .iter()
                .find(|r| path.ends_with(&format!("/{}", r[3])))
            {
                let cap = self
                    .library
                    .entries
                    .iter()
                    .find(|m| path == &format!("models/{}/draft", m.dir))
                    .map_or(0, |m| m.drafts);
                if !valid_value(row, field.read(cx).edit.text.trim(), cap) {
                    self.message = Some(format!("Check {} in Settings before restarting.", row[2]));
                    return;
                }
            }
        }
        let entries = &self.library.entries;
        let mut next = Vec::new();
        for i in self.active.iter().copied().chain(0..entries.len()) {
            let m = &entries[i];
            if self.forms.served(m) && !next.contains(&i) {
                next.push(i);
            }
        }
        self.active = next;
        self.model = 0;
        self.session = 0;
        self.experts = false;
        self.confirm = false;
        self.running = true;
        self.message = Some(format!("Restarted {} simulated models", self.active.len()));
    }
    /// The short labels used by the isolated gallery.
    pub(super) fn sample_name(&self, i: usize) -> String {
        let m = &self.library.entries[i];
        let label = match m.name.as_str() {
            "Qwen4-35B-A3B-NVFP4" => "Qwen4-35B-A3B",
            "MiniMax-H3-Image" => "MiniMax-H3",
            _ => m.short(),
        };
        self.forms
            .get(&format!("models/{}/id", m.dir), label)
            .to_owned()
    }
    /// Clear the temporary edits on the active page.
    pub(super) fn simulate_reset(&mut self) {
        let prefix = self.scope(self.page);
        if prefix.is_empty() {
            return;
        }
        let reset = |s: &String| {
            !s.starts_with(&prefix)
                || s == "server/port"
                || s == "server/api_key_file"
                || s == &format!("{prefix}serve")
        };
        self.forms.enabled.retain(|k, _| reset(k));
        self.forms.fields.retain(|k, _| reset(k));
        self.forms.values.retain(|k, _| reset(k));
        self.message = Some("Defaults restored in the preview".into());
    }
    /// Toggle the simulated server without starting a child.
    pub(super) fn simulate_power(&mut self, cx: &mut Context<Self>) {
        if !self.running {
            let selection = (self.model, self.session, self.canvas.reader_open);
            self.restart(cx);
            if self.running && self.page == SAVED {
                self.go(MODELS);
                if selection.0 < self.active.len() {
                    (self.model, self.session, self.canvas.reader_open) = selection;
                }
            }
        } else if !self.stop_armed {
            self.stop_armed = true
        } else {
            self.disconnected();
            self.message = Some("Simulation stopped".into())
        }
    }
}

/// Synthetic messages supplied to the common reader by isolated tests.
pub(super) fn transcript(index: usize) -> SessionText {
    let source = super::states::data();
    let session = &source.sessions[index];
    let mut text = SessionText {
        session: session.number,
        tokens: session.tokens,
        context_length: source.context,
        ..Default::default()
    };
    let end = &source.endings[index];
    for (role, body) in source
        .conversation
        .iter()
        .map(|[role, body]| (role.as_str(), body.as_str()))
        .chain([("user", end[0].as_str()), ("assistant", end[1].as_str())])
    {
        text.messages.push(Message {
            role: role.into(),
            role_token: format!("<|im_start|>{role}\n"),
            parts: vec![Part::Text(body.into()), Part::Tag("<|im_end|>\n".into())],
            ..Default::default()
        });
    }
    text
}

/// Only the isolated replay can advance a download without the worker.
impl pages::Transfer {
    /// Restart a completed sample transfer, or toggle pause and resume.
    pub(super) fn simulate_toggle(&mut self) {
        if self.fraction >= 1. {
            self.fraction = 0.;
        }
        self.active = !self.active;
    }
    /// The replay timer advances only in isolated UI checks.
    pub fn advance(&mut self, dt: f32) -> bool {
        if self.active {
            self.fraction = (self.fraction + dt.min(0.1) / 8.).min(1.);
            self.active = self.fraction < 1.;
        }
        self.active
    }
}

/// Numbers for the disconnected chart fixtures.
pub(super) fn reading(id: usize) -> (String, &'static str) {
    match id {
        BUSY => ("76".into(), "%"),
        DISK => ("2.42".into(), "GB/s"),
        DRAFT => ("68.2".into(), "%"),
        _ => ("58.4".into(), "tok/s"),
    }
}

/// Details corresponding to the disconnected chart fixtures.
pub(super) fn breakdown(id: usize) -> Vec<(&'static str, String)> {
    let rows = match id {
        STATES => {
            let sessions = &states::data().sessions;
            return vec![
                ("Sessions", sessions.len().to_string()),
                (
                    "Snapshots",
                    sessions
                        .iter()
                        .map(|s| s.snapshots.len())
                        .sum::<usize>()
                        .to_string(),
                ),
            ];
        }
        THROUGHPUT => vec![("30s average", "56.7 tok/s"), ("This run", "49.8 tok/s")],
        BUSY => vec![("Recent", "71%"), ("This run", "66%")],
        DISK => vec![("Read wait", "4.2 ms/tok"), ("Expert hits", "89.5%")],
        DRAFT => vec![
            ("Accepted", "682"),
            ("Proposed", "1,000"),
            ("Kept per pass", "2.73"),
            ("Lookup", "42%"),
        ],
        _ => vec![],
    };
    rows.into_iter()
        .map(|(label, value)| (label, value.into()))
        .collect()
}

/// Average the preview series over the requested column width.
pub(super) fn series(series: usize, span: usize) -> Vec<f32> {
    let samples = &samples().series[series];
    (0..samples.len())
        .map(|i| {
            let take = (span * 2 + 1).min(i + 1);
            samples[i + 1 - take..=i].iter().sum::<f32>() / take as f32
        })
        .collect()
}
