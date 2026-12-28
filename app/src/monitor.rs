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

/// A progress bar uses measured token counts independently of the display text.
#[derive(Deserialize)]
pub(super) struct RequestRow {
    /// Server request number.
    pub id: String,
    /// Model name used by the client.
    pub model: String,
    /// Short stage label.
    pub stage: String,
    /// Reading for this stage, including units.
    pub detail: String,
    /// Fraction of prompt tokens already processed or reused.
    #[serde(default)]
    pub prefill: Option<f32>,
}

/// Readings belong to one server start and one ordering of model IDs.
#[derive(Default)]
pub(super) struct Monitor {
    /// Latest status including session trees and routes.
    pub status: ServerStatus,
    /// Readings retained for the desktop charts.
    pub history: Option<Samples>,
    /// Newest log entries first.
    pub log: Vec<[String; 3]>,
    /// Active requests followed by recently completed ones.
    pub requests: Vec<RequestRow>,
    /// Number of active or waiting rows at the front.
    pub active: usize,
}
/// Each reported time span gets one control, ordered from short to long.
pub fn periods(windows: Windows) -> Vec<f64> {
    let mut spans = vec![windows.now, windows.recent, windows.history];
    spans.sort_by(f64::total_cmp);
    spans.dedup();
    spans
}
/// Clamp outgoing panels when a reconnect changes the number of choices.
pub fn period_seconds(windows: Windows, index: usize) -> f64 {
    let spans = periods(windows);
    spans[index.min(spans.len() - 1)]
}
/// Keep distinct intervals distinguishable even when they are not whole minutes.
pub fn interval_label(seconds: f64) -> String {
    if seconds % 3600. == 0. {
        format!("{} h", seconds / 3600.)
    } else if seconds % 60. == 0. {
        format!("{} min", seconds / 60.)
    } else {
        format!("{seconds} s")
    }
}
/// The metrics have the same order on the activity selector and in the plot.
pub fn metrics(r: Rates) -> [Option<f64>; 5] {
    [
        r.decode_tokens_per_second,
        r.target_gpu_fraction.map(|v| v * 100.),
        r.expert_gb_per_second,
        r.draft_acceptance.map(|v| v * 100.),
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
/// Count cache reuse once. Oversized and partial status frames cannot overfill the bar.
pub(super) fn prompt_progress(request: &eremite_core::view::status::Request) -> (u64, u64, f32) {
    let total = request.prompt_tokens;
    let done = request
        .prefilled_tokens
        .saturating_add(request.reused_tokens)
        .min(total);
    (done, total, done as f32 / total.max(1) as f32)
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
                let (done, total, portion) = prompt_progress(request);
                let prefill = matches!(request.status, Activity::Prefill).then_some(portion);
                let progress = match request.status {
                    Activity::Waiting => format!("{} tokens", request.prompt_tokens),
                    Activity::Prefill => format!("{done} / {total}"),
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
                rows.push(RequestRow {
                    id: request.id.to_string(),
                    model: model.id.clone(),
                    stage: stage.into(),
                    detail: progress,
                    prefill,
                });
            }
        }
        self.active = rows.len();
        // Keep only a bounded tail of finished requests and never cut off active ones.
        let mut ids: HashSet<_> = rows
            .iter()
            .map(|r| (r.id.clone(), r.model.clone()))
            .collect();
        for mut row in self.requests.drain(..) {
            if rows.len() >= self.active + eremite_core::view::samples::CHART_COLUMNS {
                break;
            }
            if ids.insert((row.id.clone(), row.model.clone())) {
                row.stage = "Done".into();
                row.prefill = None;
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
            |h| h.rates(period_seconds(h.windows, period), None),
        )
    }
    /// Use a single vertical scale per metric and retain the time of each interval.
    pub fn series(&self, metric: usize, period: usize) -> Vec<f32> {
        let Some(h) = &self.history else {
            return vec![];
        };
        let end = h.samples.back().map_or(0., |s| s.at);
        let width = period_seconds(h.windows, period);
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
    pub(super) fn map_active(&mut self) {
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
    }
    /// A new server run invalidates the selected session. Reordering the disk list does not.
    pub(super) fn reset_activity(&mut self) {
        self.tabs.open = false;
        self.model = 0;
        self.session = 0;
        self.experts = false;
        self.canvas = Default::default();
        self.invalidate_session();
    }
    /// The selected inventory index need not be the index in the server response.
    pub(super) fn served(&self, index: usize) -> Option<&ServedModel> {
        if !self.running {
            return None;
        }
        let slot = self.active.iter().position(|&i| i == index)?;
        self.live.as_ref()?.monitor.status.models.get(slot)
    }
    /// Use the live log or an explicit replay fixture.
    pub(super) fn log_rows(&self) -> &[[String; 3]] {
        if let Some(l) = &self.live {
            return &l.monitor.log;
        }
        #[cfg(any(test, feature = "snapshots"))]
        return &simulation::samples().log;
        #[cfg(not(any(test, feature = "snapshots")))]
        &[]
    }
    /// Keep request history separate from the live queue.
    pub(super) fn request_rows(&self, history: bool) -> &[RequestRow] {
        if let Some(l) = &self.live {
            let m = &l.monitor;
            if history {
                &m.requests
            } else {
                &m.requests[..m.active]
            }
        } else {
            #[cfg(any(test, feature = "snapshots"))]
            return &simulation::samples().requests;
            #[cfg(not(any(test, feature = "snapshots")))]
            &[]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eremite_app::feed::Windows as Reported;
    /// Equal server windows may only produce one selector each.
    #[test]
    fn repeated_history_windows_are_one_choice() {
        let p = periods(Windows {
            now: 5.,
            recent: 60.,
            history: 60.,
        });
        assert!(p.windows(2).all(|pair| pair[0] < pair[1]), "{p:?}");
        assert_eq!(p.last(), Some(&60.));
    }
    /// Prefill reports prompt progress and cannot add a speed trace to the chart.
    #[test]
    fn progress_is_separate_from_throughput() {
        let rates = Rates {
            prefill_tokens_per_second: Some(850.),
            ..Default::default()
        };
        assert!(metrics(rates).iter().all(Option::is_none));
    }
    /// Reused tokens count once, a missing denominator stays finite and completion clears the bar.
    #[test]
    fn prefill_has_a_bounded_progress_fraction() {
        let mut feed = Monitor::default();
        let mut status = ServerStatus {
            models: vec![ServedModel::default()],
            ..Default::default()
        };
        for (i, (done, cached, total, want)) in
            [(0, 0, 0, 0.), (25, 15, 100, 0.4), (u64::MAX, 1, 100, 1.)]
                .into_iter()
                .enumerate()
        {
            status.models[0].status.requests = vec![eremite_core::view::status::Request {
                status: Activity::Prefill,
                prompt_tokens: total,
                reused_tokens: cached,
                prefilled_tokens: done,
                ..Default::default()
            }];
            feed.update(i as f64, status.clone());
            assert_eq!(feed.requests[0].prefill, Some(want));
        }
        status.models[0].status.requests.clear();
        feed.update(4., status);
        assert!(feed.requests[0].prefill.is_none());
        assert_ne!(interval_label(61.), interval_label(60.));
    }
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
        assert_eq!(feed.requests[0].stage, "Done");
        first.started = 2;
        assert!(feed.update(3., first));
        assert!(feed.requests.is_empty() && feed.log.is_empty());
        assert_eq!(feed.history.unwrap().samples.len(), 1);
    }
}
