//! What the terminal UI keeps of the history window: one sample of every
//! model's status for each column of the history charts. The samples live in
//! the view's memory only. The figures "now" and "recent" are means over the
//! samples of their windows.

use std::collections::{HashMap, VecDeque};

use crate::view::status::{Activity, ModelStatus, Speculation, Timing};

/// The columns of the history charts. Each column shows one sample. 120
/// columns fit beside the charts' scale and labels on a terminal of 160
/// columns.
pub const CHART_COLUMNS: usize = 120;

/// The bytes of one GB, for the reads from the SSD.
const GB: f64 = 1e9;
/// The bytes of a decimal megabyte of expert payload.
const MB: f64 = 1e6;
/// The milliseconds of one second.
const MILLISECONDS_PER_SECOND: f64 = 1e3;

/// The windows of the figures, in seconds. Each one is a setting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Windows {
    /// The seconds that the "now" figures average.
    pub now: f64,
    /// The seconds that the "recent" figures average.
    pub recent: f64,
    /// The seconds that the history charts span.
    pub history: f64,
}

impl Windows {
    /// Returns the seconds between two samples: the history window spread
    /// over the charts' columns.
    pub fn sample_seconds(&self) -> f64 {
        self.history / CHART_COLUMNS as f64
    }

    /// Returns how many samples a window of `seconds` holds, at least one.
    pub fn count_samples(&self, seconds: f64) -> usize {
        ((seconds / self.sample_seconds()).round() as usize).max(1)
    }
}

/// A model's figures in one sample, since the sample before.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelSample {
    /// The tokens per second that the model decoded. None while it decoded
    /// nothing.
    pub decoding: Option<f64>,
    /// The prompt tokens per second that it prefilled. None while it
    /// prefilled nothing.
    pub prefill: Option<f64>,
    /// The share of the decoded rows' experts that were ready when needed.
    pub hit: Option<f64>,
    /// The milliseconds that each decoded row waited for expert reads.
    pub read_wait_ms: Option<f64>,
    /// What each of the model's running requests did, by its number.
    pub requests: Vec<(u64, Activity)>,
    /// The model's requests that began to run since the sample before.
    pub arrivals: Vec<u64>,
    /// The images and videos that the model finished since the sample before.
    pub made: u64,
    /// The denoising steps per second that it ran, of images and videos.
    /// None while it ran none.
    pub steps: Option<f64>,
    /// Draft-head verify passes finished since the sample before.
    pub draft_passes: u64,
    /// Draft-head tokens offered since the sample before.
    pub draft_offered: u64,
    /// Draft-head tokens accepted since the sample before.
    pub draft_accepted: u64,
    /// Context-lookup verify passes finished since the sample before.
    pub lookup_passes: u64,
    /// Context-lookup tokens offered since the sample before.
    pub lookup_offered: u64,
    /// Context-lookup tokens accepted since the sample before.
    pub lookup_accepted: u64,
}

impl ModelSample {
    /// Returns the draft-head acceptance share in this sample, or None when no
    /// draft tokens were offered.
    pub fn draft_acceptance(&self) -> Option<f64> {
        find_acceptance_share(self.draft_offered, self.draft_accepted)
    }

    /// Returns the context-lookup acceptance share in this sample, or None
    /// when no lookup tokens were offered.
    pub fn lookup_acceptance(&self) -> Option<f64> {
        find_acceptance_share(self.lookup_offered, self.lookup_accepted)
    }

    /// Returns `(passes, offered, accepted)` for draft-head verification.
    pub fn draft_counts(&self) -> (u64, u64, u64) {
        (self.draft_passes, self.draft_offered, self.draft_accepted)
    }

    /// Returns `(passes, offered, accepted)` for context-lookup verification.
    pub fn lookup_counts(&self) -> (u64, u64, u64) {
        (
            self.lookup_passes,
            self.lookup_offered,
            self.lookup_accepted,
        )
    }
}

/// One sample of every model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sample {
    /// Time since the previous poll in seconds.
    pub seconds: f64,
    /// When the sample was taken: seconds since the view started.
    pub at: f64,
    /// Each model's figures, in the configured order.
    pub models: Vec<ModelSample>,
    /// The share of all models' decoding time in which the GPU was busy.
    pub gpu_busy: Option<f64>,
    /// The GB per second that the server read from the SSD while a model
    /// worked.
    pub ssd_read: Option<f64>,
}

impl Sample {
    /// Returns the sum of `figure` over the models that have it, or None when
    /// none has it.
    pub fn sum_models(&self, figure: impl Fn(&ModelSample) -> Option<f64>) -> Option<f64> {
        let known: Vec<f64> = self.models.iter().filter_map(figure).collect();
        (!known.is_empty()).then(|| known.iter().sum())
    }

    /// Returns the sum of `(passes, offered, accepted)` draft-head counts
    /// across every model in this sample.
    pub fn draft_counts(&self) -> (u64, u64, u64) {
        sum_triples(self.models.iter().map(ModelSample::draft_counts))
    }

    /// Returns the sum of `(passes, offered, accepted)` context-lookup counts
    /// across every model in this sample.
    pub fn lookup_counts(&self) -> (u64, u64, u64) {
        sum_triples(self.models.iter().map(ModelSample::lookup_counts))
    }

    /// Returns the token-weighted draft-head acceptance share across all
    /// models in this sample, or None when none offered draft tokens.
    pub fn draft_acceptance(&self) -> Option<f64> {
        let (_, offered, accepted) = self.draft_counts();
        find_acceptance_share(offered, accepted)
    }

    /// Returns the token-weighted context-lookup acceptance share across all
    /// models in this sample, or None when none offered lookup tokens.
    pub fn lookup_acceptance(&self) -> Option<f64> {
        let (_, offered, accepted) = self.lookup_counts();
        find_acceptance_share(offered, accepted)
    }

    /// Returns what request `id` of the model at `model` did in the sample, or
    /// None when it did not run.
    pub fn find_activity(&self, model: usize, id: u64) -> Option<Activity> {
        self.models
            .get(model)
            .and_then(|sample| sample.requests.iter().find(|&&(other, _)| other == id))
            .map(|&(_, activity)| activity)
    }
}

/// Lists the requests that ran in `samples`, in the order that they first
/// ran, each with its model's index.
pub fn list_requests<'a>(samples: impl IntoIterator<Item = &'a Sample>) -> Vec<(u64, usize)> {
    let mut requests: Vec<(u64, usize)> = Vec::new();
    for sample in samples {
        for (i, model) in sample.models.iter().enumerate() {
            for &(id, _) in &model.requests {
                if !requests.iter().any(|&(other, _)| other == id) {
                    requests.push((id, i));
                }
            }
        }
    }
    requests
}

/// A history chart's top is the lowest of these times a power of ten that
/// holds its highest column.
const SCALE_STEPS: [f64; 10] = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0];

/// Returns the top of a history chart whose highest column is `value`: the
/// lowest step of SCALE_STEPS times a power of ten that holds it.
pub fn find_chart_top(value: f64) -> f64 {
    let power = 10f64.powf(value.max(f64::MIN_POSITIVE).log10().floor());
    SCALE_STEPS
        .into_iter()
        .map(|step| step * power)
        .find(|&top| top >= value)
        .unwrap_or(SCALE_STEPS[SCALE_STEPS.len() - 1] * power)
}

/// Raw work and duration for a single reading or a difference between two readings.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Measurements {
    /// Tokens generated by completed and live requests.
    pub generated_tokens: u64,
    /// Uncached tokens in completed prefills.
    pub prefilled_tokens: u64,
    /// Time in target decode calls, including verification.
    pub target_seconds: f64,
    /// Main queue time during target calls.
    pub gpu_seconds: f64,
    /// Time target calls waited for expert reads.
    pub read_wait_seconds: f64,
    /// Expert payload bytes across all phases.
    pub expert_read_bytes: u64,
    /// Expert payload bytes for target calls.
    pub decode_read_bytes: u64,
    /// Expert selections by source, including rejected target rows.
    pub sources: [u64; 5],
    /// Elapsed wall time for each phase.
    pub timing: Timing,
    /// Offered and accepted tokens by proposal source.
    pub speculation: Speculation,
}

/// Rates from matching token, byte and time counters. A missing denominator gives None.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Rates {
    /// Uncached prompt tokens per second through all layers.
    pub prefill_tokens_per_second: Option<f64>,
    /// Generated tokens per second of decode wall time.
    pub decode_tokens_per_second: Option<f64>,
    /// Decimal megabytes of target expert reads per generated token.
    pub target_expert_mb_per_token: Option<f64>,
    /// Milliseconds waiting for target expert reads per generated token.
    pub read_wait_ms_per_token: Option<f64>,
    /// Fraction of selections served from cache or by read-ahead, including late arrivals.
    pub expert_hit_fraction: Option<f64>,
    /// Fraction of selections ready without waiting.
    pub expert_ready_fraction: Option<f64>,
    /// Decimal gigabytes of expert reads per second of active work.
    pub expert_gb_per_second: Option<f64>,
    /// Main GPU queue busy share during target calls.
    pub target_gpu_fraction: Option<f64>,
    /// Fraction of offered draft tokens accepted.
    pub draft_acceptance: Option<f64>,
    /// Fraction of offered lookup tokens accepted.
    pub lookup_acceptance: Option<f64>,
}

/// Returns a rate only when the denominator was measured.
fn ratio(amount: f64, base: f64) -> Option<f64> {
    (base > 0.0).then(|| amount / base)
}

impl Measurements {
    /// Reads live and completed work. Older servers only time the target calls.
    pub fn of(status: &ModelStatus) -> Self {
        let target = &status.model_decode;
        let engine = &status.engine_counters;
        Self {
            generated_tokens: status.count_generated_tokens(),
            prefilled_tokens: status.totals.prefilled_tokens,
            target_seconds: target.seconds,
            gpu_seconds: target.main_queue_gpu_seconds,
            read_wait_seconds: target.read_wait_seconds,
            expert_read_bytes: engine.expert_read_bytes,
            decode_read_bytes: engine
                .decode_read_bytes
                .unwrap_or_else(|| (target.requested_expert_gb * GB).round() as u64),
            sources: engine.decode_expert_sources,
            timing: status.timing.unwrap_or(Timing {
                decode_seconds: target.seconds,
                prefill_seconds: status.totals.prefill_seconds,
                active_seconds: target.seconds + status.totals.prefill_seconds,
            }),
            speculation: status.speculation,
        }
    }

    /// Subtracts matching readings before dividing, including for short cached replies.
    pub fn since(self, before: Self) -> Self {
        Self {
            generated_tokens: self
                .generated_tokens
                .saturating_sub(before.generated_tokens),
            prefilled_tokens: self
                .prefilled_tokens
                .saturating_sub(before.prefilled_tokens),
            target_seconds: (self.target_seconds - before.target_seconds).max(0.0),
            gpu_seconds: (self.gpu_seconds - before.gpu_seconds).max(0.0),
            read_wait_seconds: (self.read_wait_seconds - before.read_wait_seconds).max(0.0),
            expert_read_bytes: self
                .expert_read_bytes
                .saturating_sub(before.expert_read_bytes),
            decode_read_bytes: self
                .decode_read_bytes
                .saturating_sub(before.decode_read_bytes),
            sources: std::array::from_fn(|i| self.sources[i].saturating_sub(before.sources[i])),
            timing: self.timing.since(before.timing),
            speculation: self.speculation.since(before.speculation),
        }
    }

    /// Converts an interval or a cumulative reading to the status rates.
    pub fn rates(self) -> Rates {
        let tokens = self.generated_tokens as f64;
        Rates {
            prefill_tokens_per_second: ratio(
                self.prefilled_tokens as f64,
                self.timing.prefill_seconds,
            ),
            decode_tokens_per_second: ratio(tokens, self.timing.decode_seconds),
            target_expert_mb_per_token: ratio(self.decode_read_bytes as f64 / MB, tokens),
            read_wait_ms_per_token: ratio(self.read_wait_seconds * MILLISECONDS_PER_SECOND, tokens),
            expert_hit_fraction: find_hit_share(self.sources),
            expert_ready_fraction: ratio(
                (self.sources[0] + self.sources[1]) as f64,
                self.sources.iter().sum::<u64>() as f64,
            ),
            expert_gb_per_second: ratio(
                self.expert_read_bytes as f64 / GB,
                self.timing.active_seconds,
            ),
            target_gpu_fraction: ratio(self.gpu_seconds, self.target_seconds)
                .map(|share| share.clamp(0.0, 1.0)),
            draft_acceptance: find_acceptance_share(
                self.speculation.draft_offered,
                self.speculation.draft_accepted,
            ),
            lookup_acceptance: find_acceptance_share(
                self.speculation.lookup_offered,
                self.speculation.lookup_accepted,
            ),
        }
    }
}

impl std::iter::Sum for Measurements {
    /// Sums independent work. For simultaneous models the caller supplies their common clock.
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |mut all, m| {
            all.generated_tokens += m.generated_tokens;
            all.prefilled_tokens += m.prefilled_tokens;
            all.target_seconds += m.target_seconds;
            all.gpu_seconds += m.gpu_seconds;
            all.read_wait_seconds += m.read_wait_seconds;
            all.expert_read_bytes += m.expert_read_bytes;
            all.decode_read_bytes += m.decode_read_bytes;
            for (count, n) in all.sources.iter_mut().zip(m.sources) {
                *count += n;
            }
            all.timing.prefill_seconds += m.timing.prefill_seconds;
            all.timing.decode_seconds += m.timing.decode_seconds;
            all.timing.active_seconds += m.timing.active_seconds;
            all.speculation.draft_passes += m.speculation.draft_passes;
            all.speculation.draft_offered += m.speculation.draft_offered;
            all.speculation.draft_accepted += m.speculation.draft_accepted;
            all.speculation.lookup_passes += m.speculation.lookup_passes;
            all.speculation.lookup_offered += m.speculation.lookup_offered;
            all.speculation.lookup_accepted += m.speculation.lookup_accepted;
            all
        })
    }
}

/// A model's counters at a sample. The next sample takes the differences.
#[derive(Clone, Copy, Debug, Default)]
struct Counters {
    /// The tokens that the model's requests generated.
    generated_tokens: u64,
    /// Prompt tokens of ended prefills that completed all layers.
    ended_prefill_tokens: u64,
    /// Wall-clock seconds of ended prefills.
    ended_prefill_seconds: f64,
    /// The seconds of its decoding calls.
    decode_seconds: f64,
    /// The seconds in which the GPU was busy with them.
    decode_gpu_seconds: f64,
    /// The rows that its decoding computed.
    decode_rows: u64,
    /// The seconds that the decoded rows waited for expert reads.
    read_wait_seconds: f64,
    /// The decoded rows' experts by where each one was.
    sources: [u64; 5],
    /// The bytes of experts that the model read.
    expert_read_bytes: u64,
    /// Whether a request of the model prefilled or decoded.
    worked: bool,
    /// The images and videos that the model finished.
    made: u64,
    /// The denoising steps that it ran, of images and videos.
    denoise_steps: u64,
    /// Cumulative speculative verification counters.
    speculation: Speculation,
}

impl Counters {
    /// Returns the counters of `status`.
    fn of(status: &ModelStatus) -> Counters {
        Counters {
            generated_tokens: status.count_generated_tokens(),
            ended_prefill_tokens: status.totals.prefilled_tokens,
            ended_prefill_seconds: status.totals.prefill_seconds,
            decode_seconds: status.model_decode.seconds,
            decode_gpu_seconds: status.model_decode.main_queue_gpu_seconds,
            decode_rows: status.model_decode.computed_rows,
            read_wait_seconds: status.model_decode.read_wait_seconds,
            sources: status.engine_counters.decode_expert_sources,
            expert_read_bytes: status.engine_counters.expert_read_bytes,
            worked: status
                .requests
                .iter()
                .any(|request| request.status != Activity::Waiting),
            made: status.engine_counters.generated_images + status.engine_counters.generated_videos,
            denoise_steps: status.engine_counters.image_steps + status.engine_counters.video_steps,
            speculation: status.speculation,
        }
    }
}

/// The samples of the history window, and what the next sample needs.
#[derive(Clone, Debug)]
pub struct Samples {
    /// The windows of the figures.
    pub windows: Windows,
    /// The samples, the oldest first.
    pub samples: VecDeque<Sample>,
    /// Each model's counters at the latest sample.
    counters: Vec<Counters>,
    /// Each decoding request's generated tokens at the samples of the now
    /// window, by the request's number: when, and how many.
    tracks: HashMap<u64, VecDeque<(f64, u64)>>,
}

impl Samples {
    /// Returns no samples yet, for figures over `windows`.
    pub fn new(windows: Windows) -> Samples {
        Samples {
            windows,
            samples: VecDeque::new(),
            counters: Vec::new(),
            tracks: HashMap::new(),
        }
    }

    /// Adds a sample of `statuses`, every model's status, taken `at` seconds
    /// after the view started. It drops the samples that no window needs.
    pub fn add_sample(&mut self, at: f64, statuses: &[ModelStatus]) {
        let counters: Vec<Counters> = statuses.iter().map(Counters::of).collect();
        let before = self.samples.back();
        let seconds = before.map_or(0.0, |sample| at - sample.at);
        let compared = seconds > 0.0 && self.counters.len() == counters.len();
        let mut models = Vec::new();
        for (i, (status, now)) in statuses.iter().zip(&counters).enumerate() {
            let requests: Vec<(u64, Activity)> = status
                .requests
                .iter()
                .filter(|request| request.status != Activity::Waiting)
                .map(|request| (request.id, request.status))
                .collect();
            let ran_before = |id: u64| {
                before
                    .and_then(|sample| sample.models.get(i))
                    .is_some_and(|model| model.requests.iter().any(|&(other, _)| other == id))
            };
            let mut sample = ModelSample {
                arrivals: if compared {
                    requests
                        .iter()
                        .map(|&(id, _)| id)
                        .filter(|&id| !ran_before(id))
                        .collect()
                } else {
                    Vec::new()
                },
                requests,
                ..ModelSample::default()
            };
            if compared {
                let then = self.counters[i];
                sample.decoding = (now.generated_tokens > then.generated_tokens
                    || has_activity(status, Activity::Decoding))
                .then(|| {
                    now.generated_tokens.saturating_sub(then.generated_tokens) as f64 / seconds
                });
                sample.prefill = find_prefill_speed(status, *now, then);
                let sources: [u64; 5] =
                    std::array::from_fn(|k| now.sources[k].saturating_sub(then.sources[k]));
                sample.hit = find_hit_share(sources);
                let rows = now.decode_rows.saturating_sub(then.decode_rows);
                sample.read_wait_ms = (rows > 0).then(|| {
                    (now.read_wait_seconds - then.read_wait_seconds).max(0.0) / rows as f64
                        * MILLISECONDS_PER_SECOND
                });
                sample.made = now.made.saturating_sub(then.made);
                let steps = now.denoise_steps.saturating_sub(then.denoise_steps);
                sample.steps = (steps > 0 || has_activity(status, Activity::Generating))
                    .then(|| steps as f64 / seconds);
                sample.draft_passes = now
                    .speculation
                    .draft_passes
                    .saturating_sub(then.speculation.draft_passes);
                sample.draft_offered = now
                    .speculation
                    .draft_offered
                    .saturating_sub(then.speculation.draft_offered);
                sample.draft_accepted = now
                    .speculation
                    .draft_accepted
                    .saturating_sub(then.speculation.draft_accepted);
                sample.lookup_passes = now
                    .speculation
                    .lookup_passes
                    .saturating_sub(then.speculation.lookup_passes);
                sample.lookup_offered = now
                    .speculation
                    .lookup_offered
                    .saturating_sub(then.speculation.lookup_offered);
                sample.lookup_accepted = now
                    .speculation
                    .lookup_accepted
                    .saturating_sub(then.speculation.lookup_accepted);
            }
            models.push(sample);
        }
        let (mut gpu_busy, mut ssd_read) = (None, None);
        if compared {
            let then = &self.counters;
            let decode_seconds: f64 = (0..counters.len())
                .map(|i| counters[i].decode_seconds - then[i].decode_seconds)
                .sum();
            let gpu_seconds: f64 = (0..counters.len())
                .map(|i| counters[i].decode_gpu_seconds - then[i].decode_gpu_seconds)
                .sum();
            gpu_busy =
                (decode_seconds > 0.0).then(|| (gpu_seconds / decode_seconds).clamp(0.0, 1.0));
            let worked = (0..counters.len()).any(|i| counters[i].worked || then[i].worked);
            let read: u64 = (0..counters.len())
                .map(|i| {
                    counters[i]
                        .expert_read_bytes
                        .saturating_sub(then[i].expert_read_bytes)
                })
                .sum();
            ssd_read = worked.then(|| read as f64 / GB / seconds);
        }
        self.track_requests(at, statuses);
        self.counters = counters;
        self.samples.push_back(Sample {
            at,
            models,
            seconds: seconds.max(0.0),
            gpu_busy,
            ssd_read,
        });
        let kept = CHART_COLUMNS
            .max(self.windows.count_samples(self.windows.recent))
            .max(self.windows.count_samples(self.windows.now));
        while self.samples.len() > kept {
            self.samples.pop_front();
        }
    }

    /// Records each decoding request's generated tokens at `at`, over the now
    /// window. It forgets the requests that no longer decode.
    fn track_requests(&mut self, at: f64, statuses: &[ModelStatus]) {
        let decoding: Vec<_> = statuses
            .iter()
            .flat_map(|status| &status.requests)
            .filter(|request| request.status == Activity::Decoding)
            .collect();
        self.tracks
            .retain(|id, _| decoding.iter().any(|r| r.id == *id));
        let window = self.windows.now;
        for request in decoding {
            let track = self.tracks.entry(request.id).or_default();
            let at = request.decode_seconds.unwrap_or(at);
            if track.is_empty() && request.decode_seconds.is_some() && at > 0.0 && at <= window {
                track.push_back((0.0, 0));
            }
            if track.back().is_some_and(|&(last, _)| last == at) {
                track.pop_back();
            }
            track.push_back((at, request.generated_tokens));
            // Keep the oldest point inside the window, so that a whole window
            // lies between the ends.
            while track.len() > 2 && at - track[1].0 >= window {
                track.pop_front();
            }
        }
    }

    /// Returns the tokens per second that request `id` decoded over the now
    /// window. A known start supplies the first point for a new reply.
    pub fn find_request_speed(&self, id: u64) -> Option<f64> {
        let track = self.tracks.get(&id)?;
        let (&(first_at, first), &(last_at, last)) = (track.front()?, track.back()?);
        (last_at > first_at).then(|| last.saturating_sub(first) as f64 / (last_at - first_at))
    }

    /// Polls ending inside the window. A slow poll still represents one complete interval.
    fn recent(&self, seconds: f64) -> impl Iterator<Item = &Sample> {
        let end = self.samples.back().map_or(0.0, |s| s.at);
        self.samples
            .iter()
            .rev()
            .take_while(move |s| end - s.at < seconds)
    }

    /// Weights sampled values by actual time between polls.
    pub fn find_mean(&self, seconds: f64, figure: impl Fn(&Sample) -> Option<f64>) -> Option<f64> {
        let (sum, time) = self
            .recent(seconds)
            .filter_map(|s| figure(s).map(|v| (v, s.seconds)))
            .fold((0.0, 0.0), |(sum, time), (v, dt)| (sum + v * dt, time + dt));
        ratio(sum, time)
    }

    /// Sums `(passes, offered, accepted)` triples returned by `counts` across
    /// the samples of the latest `seconds`.
    pub fn sum_counts(
        &self,
        seconds: f64,
        counts: impl Fn(&Sample) -> (u64, u64, u64),
    ) -> (u64, u64, u64) {
        sum_triples(self.recent(seconds).map(counts))
    }

    /// Returns the token-weighted acceptance share over the latest `seconds`
    /// from `(passes, offered, accepted)` triples, or None when no tokens were
    /// offered.
    pub fn find_acceptance(
        &self,
        seconds: f64,
        counts: impl Fn(&Sample) -> (u64, u64, u64),
    ) -> Option<f64> {
        let (_, offered, accepted) = self.sum_counts(seconds, counts);
        find_acceptance_share(offered, accepted)
    }
}

/// Sums `(passes, offered, accepted)` triples component-wise.
fn sum_triples(triples: impl IntoIterator<Item = (u64, u64, u64)>) -> (u64, u64, u64) {
    triples
        .into_iter()
        .fold((0, 0, 0), |(ap, ao, aa), (p, o, a)| {
            (ap + p, ao + o, aa + a)
        })
}

/// Returns `accepted / offered` clamped to `0.0..=1.0`, or None when `offered`
/// is zero.
pub fn find_acceptance_share(offered: u64, accepted: u64) -> Option<f64> {
    (offered > 0).then(|| (accepted as f64 / offered as f64).clamp(0.0, 1.0))
}

/// Returns mean accepted tokens per verify pass, or None when `passes` is zero.
pub fn find_kept_per_pass(passes: u64, accepted: u64) -> Option<f64> {
    (passes > 0).then(|| accepted as f64 / passes as f64)
}

/// Returns cumulative `(passes, offered, accepted)` draft-head counts across
/// `statuses`.
pub fn find_draft_counts_since_start(statuses: &[&ModelStatus]) -> (u64, u64, u64) {
    sum_triples(statuses.iter().map(|status| {
        let s = status.speculation;
        (s.draft_passes, s.draft_offered, s.draft_accepted)
    }))
}

/// Returns cumulative `(passes, offered, accepted)` context-lookup counts
/// across `statuses`.
pub fn find_lookup_counts_since_start(statuses: &[&ModelStatus]) -> (u64, u64, u64) {
    sum_triples(statuses.iter().map(|status| {
        let s = status.speculation;
        (s.lookup_passes, s.lookup_offered, s.lookup_accepted)
    }))
}

/// Returns the token-weighted draft-head acceptance share since the start
/// across `statuses`, or None when no draft tokens were offered.
pub fn find_draft_acceptance_since_start(statuses: &[&ModelStatus]) -> Option<f64> {
    let (_, offered, accepted) = find_draft_counts_since_start(statuses);
    find_acceptance_share(offered, accepted)
}

/// Returns the token-weighted context-lookup acceptance share since the start
/// across `statuses`, or None when no lookup tokens were offered.
pub fn find_lookup_acceptance_since_start(statuses: &[&ModelStatus]) -> Option<f64> {
    let (_, offered, accepted) = find_lookup_counts_since_start(statuses);
    find_acceptance_share(offered, accepted)
}

/// Returns whether a request of `status` does `activity`.
fn has_activity(status: &ModelStatus, activity: Activity) -> bool {
    status
        .requests
        .iter()
        .any(|request| request.status == activity)
}

/// Returns a model's completed all-layer prefill throughput in tokens per
/// second for one sample, combining active prefilling requests that have
/// completed at least one full-layer chunk with prefills that ended since the
/// previous sample. Returns None when no all-layer tokens completed.
fn find_prefill_speed(status: &ModelStatus, now: Counters, then: Counters) -> Option<f64> {
    let mut rate = 0.0;
    let mut known = false;
    for request in &status.requests {
        if request.status == Activity::Prefill
            && let Some(speed) = request.prefill_speed()
        {
            rate += speed;
            known = true;
        }
    }
    let ended_tokens = now
        .ended_prefill_tokens
        .saturating_sub(then.ended_prefill_tokens);
    let ended_seconds = (now.ended_prefill_seconds - then.ended_prefill_seconds).max(0.0);
    if ended_tokens > 0 && ended_seconds > 0.0 {
        rate += ended_tokens as f64 / ended_seconds;
        known = true;
    }
    known.then_some(rate)
}

/// Fraction of expert selections that hit the cache or a pending prefetch.
/// Late reads count here but do not count as ready.
pub fn find_hit_share(sources: [u64; 5]) -> Option<f64> {
    ratio(
        (sources[0] + sources[1] + sources[2]) as f64,
        sources.iter().sum::<u64>() as f64,
    )
}

/// Combines all models using one server clock when the server exposes it.
fn combined<'a>(
    mut statuses: impl ExactSizeIterator<Item = &'a ModelStatus> + Clone,
) -> Measurements {
    let mut totals: Measurements = statuses.clone().map(Measurements::of).sum();
    if statuses.len() > 1
        && let Some(clock) = statuses.next().and_then(|s| s.server_timing)
    {
        totals.timing = clock;
    }
    totals
}

/// Returns generated tokens per second of decode wall time, including live replies.
pub fn find_decoding_since_start(statuses: &[&ModelStatus]) -> Option<f64> {
    combined(statuses.iter().copied())
        .rates()
        .decode_tokens_per_second
}

/// Returns uncached tokens per second of completed prefill work.
pub fn find_prefill_since_start(statuses: &[&ModelStatus]) -> Option<f64> {
    combined(statuses.iter().copied())
        .rates()
        .prefill_tokens_per_second
}

/// Returns the denoising steps per second that the model of `status` ran
/// since the start, of images and videos: its steps over its seconds of
/// making them.
pub fn find_steps_since_start(status: &ModelStatus) -> Option<f64> {
    let counters = &status.engine_counters;
    let steps = counters.image_steps + counters.video_steps;
    let seconds = counters.image_seconds + counters.video_seconds;
    (steps > 0 && seconds > 0.0).then(|| steps as f64 / seconds)
}

/// Fraction of the target call time spent on the main GPU queue.
pub fn find_gpu_busy_since_start(statuses: &[ModelStatus]) -> Option<f64> {
    combined(statuses.iter()).rates().target_gpu_fraction
}

/// Expert payload GB per active second. Older servers only time two phases.
pub fn find_ssd_read_since_start(statuses: &[ModelStatus]) -> Option<f64> {
    let mut all = combined(statuses.iter());
    if statuses.iter().all(|s| s.timing.is_none()) {
        all.expert_read_bytes = all.decode_read_bytes
            + statuses
                .iter()
                .map(|s| s.engine_counters.prefill_read_bytes)
                .sum::<u64>();
    }
    all.rates().expert_gb_per_second
}

/// Target read wait per emitted token. Older status records used computed rows.
pub fn find_read_wait_since_start(status: &ModelStatus) -> Option<f64> {
    if status.timing.is_none() {
        return ratio(
            status.model_decode.read_wait_seconds * MILLISECONDS_PER_SECOND,
            status.model_decode.computed_rows as f64,
        );
    }
    Measurements::of(status).rates().read_wait_ms_per_token
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::status::Request;

    /// The default windows: 5 s now, and 60 s recent and history.
    const WINDOWS: Windows = Windows {
        now: 5.0,
        recent: 60.0,
        history: 60.0,
    };

    #[test]
    fn a_sample_counts_what_a_model_made_and_its_steps() {
        let status = |made: u64, steps: u64| -> ModelStatus {
            let json = format!(
                r#"{{"requests": [{{"request": 9, "status": "generating"}}],
                "engine_counters": {{"generated_images": {made}, "image_steps": {steps},
                    "image_seconds": {}}}}}"#,
                steps * 2
            );
            serde_json::from_str(&json).expect("the worker's form")
        };
        let mut samples = Samples::new(WINDOWS);
        samples.add_sample(0.0, &[status(1, 8)]);
        samples.add_sample(2.0, &[status(2, 12)]);
        let newest = &samples.samples[1].models[0];
        assert_eq!(newest.made, 1);
        assert_eq!(newest.steps, Some(2.0));
        // since the start: 12 steps in 24 seconds
        assert_eq!(find_steps_since_start(&status(2, 12)), Some(0.5));
        assert_eq!(find_steps_since_start(&status(0, 0)), None);
    }

    #[test]
    fn a_charts_top_is_the_lowest_step_that_holds_its_highest_column() {
        assert_eq!(find_chart_top(28.1), 30.0);
        assert_eq!(find_chart_top(452.0), 500.0);
        assert_eq!(find_chart_top(0.5), 0.5);
        assert_eq!(find_chart_top(1.0), 1.0);
    }

    #[test]
    fn the_requests_are_listed_in_the_order_that_they_first_ran() {
        let sample = |models: Vec<Vec<(u64, Activity)>>| Sample {
            models: models
                .into_iter()
                .map(|requests| ModelSample {
                    requests,
                    ..ModelSample::default()
                })
                .collect(),
            ..Sample::default()
        };
        let samples = [
            sample(vec![vec![(4, Activity::Prefill)], vec![]]),
            sample(vec![
                vec![(4, Activity::Decoding)],
                vec![(7, Activity::Prefill)],
            ]),
            sample(vec![
                vec![(9, Activity::Prefill)],
                vec![(7, Activity::Decoding)],
            ]),
        ];
        assert_eq!(list_requests(&samples), [(4, 0), (7, 1), (9, 0)]);
        assert_eq!(samples[1].find_activity(0, 4), Some(Activity::Decoding));
        assert_eq!(samples[1].find_activity(1, 4), None);
        assert_eq!(samples[2].find_activity(3, 7), None);
    }

    /// A model's status with `requests`, `generated` tokens of ended
    /// requests, and counters that grow with `step`.
    fn status(requests: Vec<Request>, generated: u64, step: u64) -> ModelStatus {
        let mut status = ModelStatus {
            requests,
            ..ModelStatus::default()
        };
        status.totals.generated_tokens = generated;
        status.model_decode.seconds = 0.5 * step as f64;
        status.model_decode.main_queue_gpu_seconds = 0.4 * step as f64;
        status.model_decode.computed_rows = 10 * step;
        status.model_decode.read_wait_seconds = 0.01 * step as f64;
        status.engine_counters.decode_expert_sources = [90 * step, 0, 0, 0, 10 * step];
        status.engine_counters.expert_read_bytes = 1_000_000_000 * step;
        status
    }

    /// A request numbered `id` that does `status` with `generated` tokens.
    fn request(id: u64, status: Activity, generated: u64) -> Request {
        Request {
            id,
            status,
            generated_tokens: generated,
            ..Request::default()
        }
    }

    #[test]
    fn a_sample_takes_the_differences_of_the_counters() {
        let mut samples = Samples::new(WINDOWS);
        assert_eq!(WINDOWS.sample_seconds(), 0.5);
        assert_eq!(WINDOWS.count_samples(5.0), 10);
        samples.add_sample(
            0.0,
            &[status(vec![request(5, Activity::Decoding, 10)], 0, 0)],
        );
        let first = samples.samples.back().unwrap();
        assert_eq!(first.models[0].decoding, None, "no differences yet");
        assert!(first.models[0].arrivals.is_empty());
        samples.add_sample(
            0.5,
            &[status(
                vec![
                    request(5, Activity::Decoding, 24),
                    request(6, Activity::Prefill, 0),
                ],
                0,
                1,
            )],
        );
        let last = samples.samples.back().unwrap();
        let model = &last.models[0];
        // 14 tokens in 0.5 s; 90 of 100 experts in memory; 0.01 s for 10 rows
        assert_eq!(model.decoding, Some(28.0));
        assert_eq!(model.hit, Some(0.9));
        assert!((model.read_wait_ms.unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(model.arrivals, [6], "request 6 began to run");
        assert!((last.gpu_busy.unwrap() - 0.8).abs() < 1e-9);
        assert!((last.ssd_read.unwrap() - 2.0).abs() < 1e-9, "1 GB in 0.5 s");
        assert_eq!(
            samples.find_mean(5.0, |sample| sample.gpu_busy),
            last.gpu_busy
        );
        assert_eq!(last.sum_models(|model| model.decoding), Some(28.0));
        assert_eq!(find_hit_share([0; 5]), None);
        let first = &samples.samples[0];
        assert_eq!(first.sum_models(|model| model.decoding), None);
    }

    #[test]
    fn the_speeds_since_the_start_count_each_models_tokens_and_seconds() {
        let mut first = status(vec![request(5, Activity::Decoding, 100)], 500, 20);
        first.totals.prefilled_tokens = 1000;
        first.totals.prefill_seconds = 10.0;
        let mut second = status(Vec::new(), 300, 0);
        second.model_decode.seconds = 20.0;
        second.totals.prefilled_tokens = 9000;
        second.totals.prefill_seconds = 20.0;
        // 600 tokens in 10 s, then also the second model's 300 in 20 s
        assert_eq!(find_decoding_since_start(&[&first]), Some(60.0));
        assert_eq!(find_decoding_since_start(&[&first, &second]), Some(30.0));
        assert_eq!(
            find_prefill_since_start(&[&first, &second]),
            Some(10_000.0 / 30.0)
        );
        assert_eq!(find_prefill_since_start(&[]), None);
    }

    #[test]
    fn the_gpu_and_the_ssd_since_the_start_count_all_models() {
        let mut first = status(Vec::new(), 0, 20);
        first.totals.prefill_seconds = 10.0;
        first.engine_counters.prefill_read_bytes = 5_000_000_000;
        first.model_decode.requested_expert_gb = 15.0;
        let mut second = status(Vec::new(), 0, 0);
        second.model_decode.seconds = 20.0;
        second.totals.prefill_seconds = 20.0;
        let both = [first, second];
        // 8 GPU seconds in 30 s of decoding calls
        assert_eq!(find_gpu_busy_since_start(&both), Some(8.0 / 30.0));
        // 15 GB decoded and 5 GB prefilled, in 20 s and then 40 s
        assert_eq!(find_ssd_read_since_start(&both), Some(20.0 / 60.0));
        assert_eq!(find_gpu_busy_since_start(&[]), None);
    }

    #[test]
    fn metrics_request_speed_uses_the_servers_elapsed_time() {
        let mut samples = Samples::new(WINDOWS);
        for (poll, elapsed, generated) in [(1.0, 0.5, 10), (1.75, 1.0, 20)] {
            let mut live = request(5, Activity::Decoding, generated);
            live.decode_seconds = Some(elapsed);
            samples.add_sample(poll, &[status(vec![live], 0, 0)]);
        }
        assert_eq!(samples.find_request_speed(5), Some(20.0));
    }

    #[test]
    fn a_decoding_requests_speed_spans_the_now_window() {
        let mut samples = Samples::new(WINDOWS);
        for k in 0..200u64 {
            let requests = vec![request(5, Activity::Decoding, 10 * k)];
            samples.add_sample(0.5 * k as f64, &[status(requests, 0, k)]);
        }
        // 10 tokens a sample, two samples a second
        let speed = samples.find_request_speed(5).unwrap();
        assert!((speed - 20.0).abs() < 1e-9, "{speed}");
        let track = &samples.tracks[&5];
        assert!(track.back().unwrap().0 - track.front().unwrap().0 <= 5.5);
        // a request that no longer decodes is forgotten
        samples.add_sample(100.0, &[status(Vec::new(), 2000, 200)]);
        assert_eq!(samples.find_request_speed(5), None);
    }

    #[test]
    fn the_read_wait_since_the_start_is_per_decoded_row() {
        let first = status(Vec::new(), 0, 20);
        // 0.2 s for 200 rows
        let wait = find_read_wait_since_start(&first).unwrap();
        assert!((wait - 1.0).abs() < 1e-9, "{wait}");
        assert_eq!(find_read_wait_since_start(&ModelStatus::default()), None);
    }

    /// Use changes in counters to measure a single request.
    #[test]
    fn metrics_use_exact_payload_and_distinguish_a_late_prefetch() {
        let mut s = status(Vec::new(), 100, 2);
        s.timing = Some(Timing::default());
        s.engine_counters.decode_read_bytes = Some(70_000_000);
        let start = Measurements::of(&s);
        s.totals.generated_tokens += 5;
        s.totals.prefilled_tokens = 60;
        s.timing = Some(Timing {
            prefill_seconds: 2.0,
            decode_seconds: 0.5,
            active_seconds: 2.5,
        });
        s.engine_counters.decode_read_bytes = Some(80_000_000);
        s.engine_counters.decode_expert_sources[0] += 5;
        s.engine_counters.decode_expert_sources[1] += 1;
        s.engine_counters.decode_expert_sources[2] += 3;
        s.engine_counters.decode_expert_sources[4] += 1;
        s.speculation.record_verify(4, 1, false);
        s.speculation.record_verify(2, 2, true);
        let rates = Measurements::of(&s).since(start).rates();
        assert_eq!(rates.prefill_tokens_per_second, Some(30.0));
        assert_eq!(rates.decode_tokens_per_second, Some(10.0));
        assert_eq!(rates.target_expert_mb_per_token, Some(2.0));
        assert_eq!(rates.expert_hit_fraction, Some(0.9));
        assert_eq!(rates.expert_ready_fraction, Some(0.6));
        assert_eq!(rates.draft_acceptance, Some(0.25));
        assert_eq!(rates.lookup_acceptance, Some(1.0));
        assert_eq!(start.since(start).rates(), Rates::default());
    }

    /// Two overlapping replies finish in four seconds, including time outside target calls.
    #[test]
    fn metrics_decode_counts_live_tokens_and_elapsed_time_once() {
        let status: ModelStatus = serde_json::from_str(
            r#"{
            "totals":{"generated_tokens":60},
            "requests":[{"request":2,"status":"decoding","generated_tokens":20}],
            "timing":{"decode_seconds":4.0,"active_seconds":5.0},
            "model_decode":{"computed_rows":120,"seconds":3.0,"main_queue_gpu_seconds":1.5}
        }"#,
        )
        .unwrap();
        assert_eq!(find_decoding_since_start(&[&status]), Some(20.0));
        assert_eq!(find_gpu_busy_since_start(&[status]), Some(0.5));
    }

    /// A verify pass can run more rows than the number of tokens it emits.
    #[test]
    fn metrics_read_wait_uses_emitted_tokens_with_wall_timing() {
        let status: ModelStatus = serde_json::from_str(
            r#"{
            "totals":{"generated_tokens":128},
            "timing":{"decode_seconds":2.442},
            "model_decode":{"computed_rows":178,"read_wait_seconds":0.128}
        }"#,
        )
        .unwrap();
        assert_eq!(find_read_wait_since_start(&status), Some(1.0));
    }

    /// Ten tokens in a quarter second and fifteen in the next three quarters.
    #[test]
    fn metrics_windows_follow_elapsed_time_when_polling_slips() {
        let mut samples = Samples::new(WINDOWS);
        for (at, tokens) in [(0.0, 0), (0.25, 10), (1.0, 25)] {
            samples.add_sample(at, &[status(Vec::new(), tokens, 0)]);
        }
        assert_eq!(samples.find_mean(5.0, |s| s.models[0].decoding), Some(25.0));
        assert_eq!(samples.find_mean(0.5, |s| s.models[0].decoding), Some(20.0));
        samples.add_sample(10.0, &[status(Vec::new(), 25, 0)]);
        assert_eq!(samples.find_mean(5.0, |s| s.models[0].decoding), None);
    }

    #[test]
    fn the_samples_keep_the_longest_window() {
        let mut samples = Samples::new(WINDOWS);
        for k in 0..200u64 {
            let requests = vec![request(5, Activity::Decoding, 10 * k)];
            samples.add_sample(0.5 * k as f64, &[status(requests, 0, k)]);
        }
        assert_eq!(samples.samples.len(), CHART_COLUMNS);
        let longer = Windows {
            recent: 120.0,
            ..WINDOWS
        };
        let mut samples = Samples::new(longer);
        for k in 0..300u64 {
            samples.add_sample(0.5 * k as f64, &[status(Vec::new(), 0, k)]);
        }
        assert_eq!(samples.samples.len(), 240, "the recent window's 120 s");
    }

    /// Windowed acceptance weights by offered tokens rather than averaging
    /// per-sample percentages, keeps draft and lookup separate, and ignores
    /// counter resets cleanly.
    #[test]
    fn acceptance_is_weighted_by_offered_tokens_and_separates_lookup() {
        let with_spec = |speculation: Speculation| ModelStatus {
            speculation,
            ..ModelStatus::default()
        };
        let mut samples = Samples::new(WINDOWS);
        samples.add_sample(0.0, &[with_spec(Speculation::default())]);
        // Sample 1: 1 draft pass, 2/2 accepted (100%); 1 lookup pass, 1/4 accepted (25%).
        samples.add_sample(
            0.5,
            &[with_spec(Speculation {
                draft_passes: 1,
                draft_offered: 2,
                draft_accepted: 2,
                lookup_passes: 1,
                lookup_offered: 4,
                lookup_accepted: 1,
            })],
        );
        // Sample 2: 20 draft passes, +50/+100 accepted (50%); lookup unchanged.
        samples.add_sample(
            1.0,
            &[with_spec(Speculation {
                draft_passes: 21,
                draft_offered: 102,
                draft_accepted: 52,
                lookup_passes: 1,
                lookup_offered: 4,
                lookup_accepted: 1,
            })],
        );
        let now_draft = samples
            .find_acceptance(WINDOWS.now, Sample::draft_counts)
            .unwrap();
        assert!((now_draft - (52.0 / 102.0)).abs() < 1e-9, "{now_draft}");
        let now_lookup = samples
            .find_acceptance(WINDOWS.now, Sample::lookup_counts)
            .unwrap();
        assert!((now_lookup - 0.25).abs() < 1e-9, "{now_lookup}");

        // Sample 3: after a counter reset, deltas saturate at zero.
        samples.add_sample(1.5, &[with_spec(Speculation::default())]);
        assert_eq!(samples.samples.back().unwrap().draft_counts(), (0, 0, 0));
        assert_eq!(samples.samples.back().unwrap().draft_acceptance(), None);

        let a = with_spec(Speculation {
            draft_passes: 2,
            draft_offered: 10,
            draft_accepted: 7,
            lookup_passes: 1,
            lookup_offered: 5,
            lookup_accepted: 4,
        });
        let b = with_spec(Speculation {
            draft_passes: 4,
            draft_offered: 20,
            draft_accepted: 8,
            ..Speculation::default()
        });
        assert_eq!(
            find_draft_acceptance_since_start(&[&a, &b]),
            Some(15.0 / 30.0)
        );
        assert_eq!(
            find_lookup_acceptance_since_start(&[&a, &b]),
            Some(4.0 / 5.0)
        );
        assert_eq!(find_kept_per_pass(6, 15), Some(2.5));
        assert_eq!(find_acceptance_share(0, 0), None);
        assert_eq!(find_acceptance_share(4, 9), Some(1.0));
    }

    #[test]
    fn prefill_speed_ignores_partial_layers_and_polling_spikes() {
        let parse = |json: &str| -> ModelStatus {
            serde_json::from_str(json).expect("valid model status json")
        };
        let mut samples = Samples::new(WINDOWS);
        // Chunk 1 starts: layer 10 of 40, no all-layer chunk completed yet.
        samples.add_sample(
            0.0,
            &[parse(
                r#"{
                    "phase": "prefill",
                    "requests": [{
                        "request": 6, "status": "prefill", "prompt_tokens": 309396,
                        "prefilled_tokens": 0, "prefill_seconds": 0.0
                    }],
                    "engine_counters": {
                        "layers": 40, "prefill_rows": 0, "prefill_layer": 10, "prefill_rows_now": 16384
                    }
                }"#,
            )],
        );
        // Layer advances from 10 to 20 in 0.5 s, still 0 tokens through all layers.
        samples.add_sample(
            0.5,
            &[parse(
                r#"{
                    "phase": "prefill",
                    "requests": [{
                        "request": 6, "status": "prefill", "prompt_tokens": 309396,
                        "prefilled_tokens": 0, "prefill_seconds": 0.0
                    }],
                    "engine_counters": {
                        "layers": 40, "prefill_rows": 0, "prefill_layer": 20, "prefill_rows_now": 16384
                    }
                }"#,
            )],
        );
        assert_eq!(
            samples.samples.back().unwrap().models[0].prefill,
            None,
            "partial layers before the first completed chunk must not report a speed"
        );

        // Chunk 1 finishes all 40 layers (16,384 tokens in 27.4 s).
        samples.add_sample(
            1.0,
            &[parse(
                r#"{
                    "phase": "prefill",
                    "requests": [{
                        "request": 6, "status": "prefill", "prompt_tokens": 309396,
                        "prefilled_tokens": 16384, "prefill_seconds": 27.4
                    }],
                    "engine_counters": {
                        "layers": 40, "prefill_rows": 16384, "prefill_layer": 0, "prefill_rows_now": 0
                    }
                }"#,
            )],
        );
        let expected_chunk1 = 16384.0 / 27.4;
        let rate1 = samples.samples.back().unwrap().models[0]
            .prefill
            .expect("completed chunk rate");
        assert!(
            (rate1 - expected_chunk1).abs() < 1e-9,
            "expected all-layer rate {expected_chunk1}, got {rate1}"
        );

        // Chunk 2 halfway through: rate holds steady at the completed all-layer rate.
        samples.add_sample(
            1.5,
            &[parse(
                r#"{
                    "phase": "prefill",
                    "requests": [{
                        "request": 6, "status": "prefill", "prompt_tokens": 309396,
                        "prefilled_tokens": 16384, "prefill_seconds": 27.4
                    }],
                    "engine_counters": {
                        "layers": 40, "prefill_rows": 16384, "prefill_layer": 15, "prefill_rows_now": 16384
                    }
                }"#,
            )],
        );
        let rate2 = samples.samples.back().unwrap().models[0]
            .prefill
            .expect("steady all-layer rate during chunk 2");
        assert!((rate2 - expected_chunk1).abs() < 1e-9, "{rate2}");

        // A short single-chunk prefill finishes between samples (500 tokens in 0.8 s).
        samples.add_sample(
            2.0,
            &[parse(
                r#"{
                    "phase": "decode",
                    "requests": [{"request": 6, "status": "decoding", "generated_tokens": 1}],
                    "totals": {"prefilled_tokens": 500, "prefill_seconds": 0.8},
                    "engine_counters": {
                        "layers": 40, "prefill_rows": 16884, "prefill_layer": 0, "prefill_rows_now": 0
                    }
                }"#,
            )],
        );
        let ended_rate = samples.samples.back().unwrap().models[0]
            .prefill
            .expect("ended prefill rate");
        assert!((ended_rate - 625.0).abs() < 1e-9, "{ended_rate}");
    }
}
