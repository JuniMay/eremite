//! Translate one ordered stream of HTTP readings into the dashboard.
use super::*;
use eremite_app::{
    connection::expand_home,
    feed::{Kind, LogLine, ServedModel, ServerStatus},
};
use eremite_core::view::{
    samples::{Measurements, Rates, Samples, Windows},
    status::Activity,
};

/// Readings belong to one server start and one ordering of model IDs.
#[derive(Default)]
pub(super) struct Monitor {
    /// Latest status including session trees and routes.
    pub status: ServerStatus,
    /// History shared with the terminal interface.
    pub history: Option<Samples>,
    /// Newest log entries first.
    pub log: Vec<[String; 3]>,
    /// Active requests followed by recently completed ones.
    pub requests: Vec<[String; 4]>,
    /// Number of active or waiting rows at the front.
    pub active: usize,
}
/// Seconds requested by the three controls, bounded by actual retained history.
pub fn periods(windows: Windows) -> [f64; 3] {
    [windows.now, windows.recent, windows.history]
}
/// The metrics have the same order on the activity selector and in the plot.
pub fn metrics(r: Rates) -> [Option<f64>; 6] {
    [
        r.decode_tokens_per_second,
        r.target_gpu_fraction.map(|v| v * 100.),
        r.expert_gb_per_second,
        r.draft_acceptance.map(|v| v * 100.),
        r.prefill_tokens_per_second,
        r.lookup_acceptance.map(|v| v * 100.),
    ]
}
/// A missing interval has no measured rate.
pub fn value(v: Option<f64>) -> String {
    v.map_or_else(|| "—".into(), |x| format!("{x:.1}"))
}
/// Use the protocol kind even for an unknown checkpoint folder.
pub fn kind(kind: Kind) -> &'static str {
    match kind {
        Kind::Chat => "Chat",
        Kind::Image => "Image",
        Kind::Video => "Video",
        Kind::Decision => "Decision",
        Kind::Transcription => "Audio",
        Kind::Other => "Other",
    }
}
impl Monitor {
    /// Reset history on a new process, reordered models or different sample windows.
    pub fn update(&mut self, at: f64, status: ServerStatus) -> bool {
        let changed = self.status.started != status.started
            || !self
                .status
                .models
                .iter()
                .map(|m| (&m.id, &m.folder, m.kind))
                .eq(status.models.iter().map(|m| (&m.id, &m.folder, m.kind)));
        let windows = Windows {
            now: status.windows.now.max(1.),
            recent: status.windows.recent.max(1.),
            history: status.windows.history.max(1.),
        };
        if changed || self.history.as_ref().is_none_or(|s| s.windows != windows) {
            self.history = Some(Samples::new(windows));
            self.requests.clear();
            self.log.clear();
        }
        let history = self.history.as_mut().unwrap();
        let values: Vec<_> = status.models.iter().map(|m| m.status.clone()).collect();
        history.add_sample(at, &values);
        let mut rows = vec![];
        for model in &status.models {
            for request in &model.status.requests {
                let stage = match request.status {
                    Activity::Waiting => "Waiting",
                    Activity::Prefill => "Prefill",
                    Activity::Decoding => "Decoding",
                    Activity::Generating => "Generating",
                };
                let progress = match request.status {
                    Activity::Waiting => format!("{} tokens", request.prompt_tokens),
                    Activity::Prefill => format!(
                        "{} / {}",
                        request.prefilled_tokens + request.reused_tokens,
                        request.prompt_tokens
                    ),
                    Activity::Decoding => history.find_request_speed(request.id).map_or_else(
                        || format!("{} tokens", request.generated_tokens),
                        |v| format!("{v:.1} tok/s"),
                    ),
                    Activity::Generating => format!(
                        "{} / {}",
                        request.generated_images + request.generated_videos,
                        request.images_requested + request.videos_requested
                    ),
                };
                rows.push([
                    request.id.to_string(),
                    model.id.clone(),
                    stage.into(),
                    progress,
                ]);
            }
        }
        self.active = rows.len();
        // Keep only a bounded tail of finished requests and never cut off active ones.
        let mut ids: HashSet<_> = rows.iter().map(|r| (r[0].clone(), r[1].clone())).collect();
        for mut row in self.requests.drain(..) {
            if rows.len() >= self.active + eremite_core::view::samples::CHART_COLUMNS {
                break;
            }
            if ids.insert((row[0].clone(), row[1].clone())) {
                row[2] = "Done".into();
                rows.push(row)
            }
        }
        self.requests = rows;
        self.status = status;
        changed
    }
    /// The endpoint reports its retention bound with every log delta.
    pub fn append(&mut self, lines: Vec<LogLine>, kept: usize, restarted: bool) {
        if restarted {
            self.log.clear()
        }
        self.log.splice(
            0..0,
            lines
                .into_iter()
                .rev()
                .map(|l| [l.time, l.model.unwrap_or_else(|| "Server".into()), l.text]),
        );
        self.log.truncate(kept)
    }
    /// Windowed rates use deltas of counters, including both speculation sources.
    pub fn rates(&self, period: usize) -> Rates {
        self.history.as_ref().map_or_else(
            || Measurements::default().rates(),
            |h| h.rates(periods(h.windows)[period], None),
        )
    }
    /// Use a single vertical scale per metric and retain the time of each interval.
    pub fn series(&self, metric: usize, period: usize) -> Vec<f32> {
        let Some(h) = &self.history else {
            return vec![];
        };
        let end = h.samples.back().map_or(0., |s| s.at);
        let width = periods(h.windows)[period];
        let count = h
            .windows
            .count_samples(width)
            .clamp(2, eremite_core::view::samples::CHART_COLUMNS);
        let mut out = vec![0.; count];
        for sample in h.samples.iter().filter(|s| end - s.at <= width) {
            let bin = ((end - sample.at) / width * (count - 1) as f64).round() as usize;
            out[count - 1 - bin.min(count - 1)] =
                metrics(sample.interval.rates())[metric].unwrap_or_default() as f32;
        }
        out
    }
}
impl Desktop {
    /// Resolve model IDs independently of the order of folders in the library.
    pub(super) fn sync_active(&mut self) {
        let Some(live) = &self.live else { return };
        self.active.clear();
        for model in &live.monitor.status.models {
            let path = expand_home(&model.folder);
            let found = self.library.entries.iter().enumerate().position(|(i, m)| {
                !self.active.contains(&i) && self.library.root.join(&m.dir) == path
            });
            let index = found.unwrap_or_else(|| {
                let i = self.library.entries.len();
                self.library.entries.push(library::Model {
                    name: model.id.clone(),
                    dir: path.display().to_string(),
                    kind: kind(model.kind).into(),
                    model_type: None,
                    supported: true,
                    drafts: model.max_drafts,
                    state: Presence::Unverified,
                    parts: vec![],
                    bytes: 0,
                    entry: serde_json::Value::Null,
                });
                i
            });
            let item = &mut self.library.entries[index];
            item.kind = kind(model.kind).into();
            item.drafts = model.max_drafts;
            self.active.push(index)
        }
        self.tabs.open = false;
        self.model = 0;
        self.session = 0;
        self.experts = false;
        self.canvas = Default::default();
        self.invalidate_session();
    }
    /// The selected inventory index need not be the index in the server response.
    pub(super) fn served(&self, index: usize) -> Option<&ServedModel> {
        let slot = self.active.iter().position(|&i| i == index)?;
        self.live.as_ref()?.monitor.status.models.get(slot)
    }
    /// Use the live log or an explicit replay fixture.
    pub(super) fn log_rows(&self) -> &[[String; 3]] {
        self.live
            .as_ref()
            .map_or_else(|| data().log.as_slice(), |l| l.monitor.log.as_slice())
    }
    /// Keep request history separate from the live queue.
    pub(super) fn request_rows(&self, history: bool) -> &[[String; 4]] {
        if let Some(l) = &self.live {
            let m = &l.monitor;
            if history {
                &m.requests
            } else {
                &m.requests[..m.active]
            }
        } else {
            &data().requests
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eremite_app::feed::Windows as Reported;
    /// Each tab must use the reported interval, including short retention windows.
    #[test]
    fn reported_windows_drive_chart_scales() {
        let mut feed = Monitor::default();
        feed.update(
            1.,
            ServerStatus {
                windows: Reported {
                    now: 2.,
                    recent: 5.,
                    history: 30.,
                },
                ..Default::default()
            },
        );
        assert_eq!(feed.series(0, 0).len(), 8);
        assert_eq!(feed.series(0, 1).len(), 20);
        assert_eq!(feed.series(0, 2).len(), 120);
    }
    /// A restart discards request IDs, logs and deltas that belong to the old process.
    #[test]
    fn server_restart_starts_a_fresh_history() {
        let mut feed = Monitor::default();
        let mut first = ServerStatus {
            started: 1,
            models: vec![ServedModel::default()],
            ..Default::default()
        };
        first.models[0].status.requests.push(Default::default());
        feed.update(1., first.clone());
        feed.append(vec![LogLine::default()], 1, true);
        first.models[0].status.requests.clear();
        feed.update(2., first.clone());
        assert_eq!(feed.active, 0);
        assert_eq!(feed.requests[0][2], "Done");
        first.started = 2;
        assert!(feed.update(3., first));
        assert!(feed.requests.is_empty() && feed.log.is_empty());
        assert_eq!(feed.history.unwrap().samples.len(), 1);
    }
}
