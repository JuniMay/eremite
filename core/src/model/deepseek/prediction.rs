//! Online expert forecasts, cache reuse estimates and draft verification costs.
//! Forecasts belong to one pass. Completed observations belong to the engine thread.

#![forbid(unsafe_code)]

use core::cell::RefCell;
use core::ffi::c_int;

use crate::engine::expert_store::{ExpertPlace, ExpertStoreCounts};
use crate::engine::sampling::DraftPreview;

use super::types::{
    AHEAD, DS_KV_PAGE_TOKENS, EXPERTS, FEW, KEEP, LAYERS, PREDICT, ROUTER_SOFTPLUS_CUTOFF,
    RT_ROW_INTS, TOPK,
};

/// Evaluates the router's square-root softplus activation matching Metal's `route` kernel.
#[inline(always)]
pub(super) fn router_score(x: f32) -> f32 {
    let u = x.exp();
    let v = 1.0 + u;
    let base = if x > ROUTER_SOFTPLUS_CUTOFF {
        x
    } else if v == 1.0 {
        u
    } else {
        v.ln() * u / (v - 1.0)
    };
    base.sqrt()
}

/// Predicted survival needed to justify another row of Q6_K verification.
/// In long-context trials a marginal row cost about 40% of an emitted token.
const PREVIEW_SURVIVAL: f64 = 0.40;
/// Joint mass floor for a final non-greedy draw. A 15% floor let more
/// than half the extra candidates survive in an IQ1_M replay.
const ALTERNATIVE_MASS: f64 = 0.15;

/// Shorten unlikely continuations. Only the last proposal may differ from
/// the greedy block, since the next Markov bias would use the wrong token.
pub(super) fn select_preview(
    draws: DraftPreview,
    rows: &[f32],
    tokens: &mut [c_int],
    scores: &[f32],
    wait: f64,
) -> usize {
    assert_eq!(tokens.len(), scores.len());
    if wait >= PREVIEW_SURVIVAL || scores.iter().any(|x| !x.is_finite()) {
        return draws.prefix(rows, tokens, wait);
    }
    let mut survival = 1.0;
    let mut last = None;
    let width = draws.prefix_while(rows, tokens.len(), wait, |i, draw, mass| {
        if draw != tokens[i] {
            last = (survival * mass >= ALTERNATIVE_MASS).then_some(draw);
            return false;
        }
        survival /= 1.0 + (-f64::from(scores[i])).exp();
        survival >= PREVIEW_SURVIVAL
    });
    if let Some(draw) = last {
        tokens[width] = draw;
        width + 1
    } else {
        width
    }
}

/// Linearized expert IDs selected by one complete backbone pass.
type RouteSet = [u16; (LAYERS * TOPK) as usize];

/// Past selections for a single continuous stream. No token IDs or hidden states.
#[derive(Default)]
struct RouteNeighbors {
    /// Complete routes, bounded to one attention page of history.
    previous: std::collections::VecDeque<RouteSet>,
    /// Expected reuse per expert over the next cache working set.
    credit: Vec<u16>,
    /// Scratch space for sorting past steps by the number of shared experts.
    matches: Vec<(std::cmp::Reverse<usize>, usize)>,
    /// State identity, sequence position and pass number required for continuity.
    expected: Option<(usize, c_int, u64)>,
    /// Additional rows accepted by the last speculative pass. The base row always counts.
    accepted: usize,
}

impl RouteNeighbors {
    /// A different stream or a skipped step invalidates every outstanding vote.
    fn begin(&mut self, state: usize, position: c_int, step: u64) -> bool {
        let follows = self.expected == Some((state, position, step));
        if !follows {
            self.clear();
        }
        self.expected = Some((state, position + 1, step.wrapping_add(1)));
        follows
    }

    /// Releases the logical route history on a discontinuity.
    fn clear(&mut self) {
        self.expected = None;
        self.accepted = 0;
        self.previous.clear();
        self.credit.clear();
        self.matches.clear();
    }

    /// Retains at most one page of committed selections.
    fn push(&mut self, set: RouteSet) {
        if self.previous.len() == DS_KV_PAGE_TOKENS as usize {
            self.previous.pop_front();
        }
        self.previous.push_back(set);
    }

    /// Uses only the known continuations of similar, earlier selections.
    fn update(&mut self, set: RouteSet, slots: usize) {
        self.credit.clear();
        self.push(set);
        // A horizon covers as many distinct requests as the cache can hold.
        // Require that many prior matches with fully observed continuations.
        let ahead = slots.div_ceil(set.len()).max(1);
        if self.previous.len() < ahead + ahead {
            return;
        }
        let mut present = [0u8; (LAYERS * EXPERTS) as usize];
        for id in set {
            present[id as usize] = 1;
        }
        self.matches.clear();
        for (index, prior) in self
            .previous
            .iter()
            .take(self.previous.len() - ahead)
            .enumerate()
        {
            let common: usize = prior.iter().map(|&id| present[id as usize] as usize).sum();
            self.matches.push((std::cmp::Reverse(common), index));
        }
        self.matches.sort_unstable();
        self.credit.resize(present.len(), 0);
        // Count overlapping continuations once per step. Each match votes
        // for the next `ahead` sets, excluding the matching set itself.
        let mut changes = [0i32; DS_KV_PAGE_TOKENS as usize + 1];
        for &(_, index) in self.matches.iter().take(ahead) {
            changes[index + 1] += 1;
            changes[index + ahead + 1] -= 1;
        }
        let mut votes = 0;
        for (row, delta) in self.previous.iter().zip(changes) {
            votes += delta;
            if votes > 0 {
                for &id in row {
                    self.credit[id as usize] += votes as u16;
                }
            }
        }
    }
}

thread_local! {
    /// Only single-stream passes share route history, and only on the owning engine thread.
    static NEIGHBORS: RefCell<RouteNeighbors> = RefCell::new(RouteNeighbors::default());
}

/// Drops the active stream's route history when state ownership ends.
pub(super) fn clear_route_history() {
    NEIGHBORS.with_borrow_mut(|cache| *cache = RouteNeighbors::default());
}

/// Clears reuse votes when the active pass cannot extend a single sequence.
pub(super) fn break_sequence() {
    NEIGHBORS.with_borrow_mut(RouteNeighbors::clear);
}

/// Records only the committed width. A different active pass invalidates the sequence.
pub(super) fn accept_routes(state: usize, start: c_int, step: u64, kept: c_int) {
    NEIGHBORS.with_borrow_mut(|cache| {
        let next = step.wrapping_add(1);
        if cache.expected == Some((state, start + 1, next)) && (1..=FEW).contains(&kept) {
            cache.accepted = (kept - 1) as usize;
            cache.expected = Some((state, start + kept, next));
        } else {
            cache.clear();
        }
    });
}

/// Updates votes only after a complete pass from the same uninterrupted sequence.
pub(super) fn remember_routes(
    state: usize,
    position: c_int,
    step: u64,
    steps: &[[u64; LAYERS as usize]; FEW as usize],
    previous: &[[[u16; TOPK as usize]; LAYERS as usize]; FEW as usize],
    slots: usize,
) {
    NEIGHBORS.with_borrow_mut(|cache| {
        if !cache.begin(state, position, step) {
            return;
        }
        let last = core::mem::take(&mut cache.accepted);
        if steps[..=last]
            .iter()
            .flatten()
            .any(|&seen| seen != step.wrapping_sub(1))
        {
            cache.clear();
            return;
        }
        // Evaluate the neighbors once, after admitting all the committed rows.
        for (r, row) in previous[..=last].iter().enumerate() {
            let set = core::array::from_fn(|i| {
                let l = i / TOPK as usize;
                (l * EXPERTS as usize) as u16 + row[l][i % TOPK as usize]
            });
            if r < last {
                cache.push(set);
            } else {
                cache.update(set, slots);
            }
        }
    });
}

/// Applies the current reuse votes without copying an expert table.
pub(super) fn with_reuse_credit(apply: impl FnOnce(&[u16])) {
    NEIGHBORS.with_borrow(|cache| {
        if !cache.credit.is_empty() {
            apply(&cache.credit);
        }
    });
}

/// Decode forecasts made before attention and one and two layers ahead.
const STAGES: usize = DISTANCES + 1;
/// Number of candidates in the closest forecast.
const PICKS: usize = KEEP as usize;
/// Four local gaps, the distance to the selection boundary, its bounded value and the boundary gap.
const SCORE_FEATURES: usize = 7;
/// Shared features include an intercept, the current rank, layer, earlier ranks and score features.
const SHARED_FEATURES: usize =
    1 + PICKS + LAYERS as usize + DISTANCES * (PICKS + 1) + SCORE_FEATURES;

/// One scalar of an online logistic classifier.
#[derive(Default, Clone, Copy)]
struct Coefficient {
    /// Weight multiplying this input.
    weight: f32,
    /// Sum of squared gradients, used to scale updates for this input.
    squared: f32,
}

/// One model per lead time. Only the engine thread updates the weights.
#[derive(Clone)]
struct Gate {
    /// Shared signals followed by the correction for each layer and expert.
    weights: Vec<Coefficient>,
}

impl Gate {
    /// Fully resident layers need no learned weights.
    const NEW: Self = Self {
        weights: Vec::new(),
    };

    /// Estimates the probability of actual demand from the available signals.
    fn estimate(&self, x: &Signals) -> f32 {
        if self.weights.is_empty() {
            // Untrained candidates have even odds.
            return 0.5;
        }
        let mut score = 0.0;
        x.each(|i, value| score += self.weights[i].weight * value);
        (1.0 + (-score).exp()).recip()
    }

    /// Trains on the eventual selection, including predictions declined for transfer.
    fn observe(&mut self, x: &Signals, probability: f32, used: bool) {
        if self.weights.is_empty() {
            self.weights.resize(
                SHARED_FEATURES + (LAYERS * EXPERTS) as usize,
                Coefficient::default(),
            );
        }
        // Unit damping bounds the first adaptive step for a new feature.
        let error = f32::from(used) - probability;
        x.each(|i, value| {
            let c = &mut self.weights[i];
            let g = value * error;
            c.squared += g * g;
            c.weight += g / (1.0 + c.squared.sqrt());
        });
    }
}

thread_local! {
    /// Only model coefficients survive a decode pass.
    static GATES: RefCell<[Gate; STAGES]> = const { RefCell::new([const { Gate::NEW }; STAGES]) };
}

/// Inputs available before selection in the target layer.
struct Signals {
    /// Target backbone layer.
    layer: usize,
    /// Forecast expert within this layer.
    expert: usize,
    /// Zero-based position in a forecast.
    rank: usize,
    /// Ranks in earlier forecasts of the same row, with zero for absence.
    ranks: [usize; DISTANCES],
    /// Local score gaps and margin between the last selected and first unselected scores.
    gaps: [f32; SCORE_FEATURES],
}

impl Signals {
    /// Emits the active feature indices and values for scoring and learning.
    fn each(&self, mut apply: impl FnMut(usize, f32)) {
        apply(0, 1.0);
        apply(1 + self.rank, 1.0);
        apply(1 + PICKS + self.layer, 1.0);
        let mut base = 1 + PICKS + LAYERS as usize;
        for &rank in &self.ranks {
            apply(base + rank, 1.0);
            base += PICKS + 1;
        }
        for (i, gap) in self.gaps.into_iter().enumerate() {
            apply(base + i, gap);
        }
        // A router can overpredict one expert and underpredict another at the same rank.
        apply(
            SHARED_FEATURES + self.layer * EXPERTS as usize + self.expert,
            1.0,
        );
    }
}

/// One row's predictions held only until its own layer is routed.
#[derive(Clone, Copy, Default)]
struct PredictedRow {
    /// Router IDs in rank order.
    id: [c_int; PICKS],
    /// Router scores with the selection bias.
    key: [f32; PICKS],
    /// Midpoint and separation at the target's top-k boundary, when the projection is available.
    boundary: Option<(f32, f32)>,
    /// Estimated probabilities, absent for experts already in the cache.
    chance: [Option<f32>; PICKS],
    /// Number of ranked IDs.
    len: usize,
}

/// Earlier and later forecasts for one target row.
#[derive(Clone, Copy, Default)]
struct RowHistory([PredictedRow; STAGES]);

impl RowHistory {
    /// Uses only forecasts that already exist at this distance.
    fn inputs(&self, layer: usize, depth: usize, rank: usize) -> Signals {
        let row = &self.0[depth];
        let mut ranks = [0; DISTANCES];
        for (earlier, prior) in self.0.iter().enumerate().skip(depth + 1) {
            if let Some(pos) = prior.id[..prior.len]
                .iter()
                .position(|e| *e == row.id[rank])
            {
                ranks[earlier - 1] = pos + 1;
            }
        }
        let key = row.key[rank];
        let last = row.len - 1;
        let (margin, separation) = row
            .boundary
            .map_or((0.0, 0.0), |(cut, gap)| (key - cut, gap));
        Signals {
            layer,
            expert: row.id[rank] as usize,
            rank,
            ranks,
            gaps: [
                key - row.key[last],
                row.key[0] - key,
                key - row.key[(rank + 1).min(last)],
                row.key[rank.saturating_sub(1)] - key,
                margin,
                margin / (1.0 + margin.abs()),
                separation,
            ],
        }
    }

    /// Updates each lead time from the final selected expert IDs.
    fn finish(&mut self, layer: usize, selected: &[c_int], models: &mut [Gate; STAGES]) {
        for (depth, (row, model)) in self.0.iter().zip(models.iter_mut()).enumerate() {
            for (rank, &probability) in row.chance.iter().take(row.len).enumerate() {
                if let Some(p) = probability {
                    let signals = self.inputs(layer, depth, rank);
                    model.observe(&signals, p, selected.contains(&row.id[rank]));
                }
            }
        }
        *self = Self::default();
    }
}

/// Returns the estimated value of a useful read and the cost of a wrong one.
fn transfer_costs(counts: &ExpertStoreCounts, progress: f32) -> (f32, f32) {
    let total = counts.hits + counts.misses + counts.prefetch_hits;
    let resident = counts.hits as f32 / total.max(1) as f32;
    // Starting early secures a place in the queue even when the read is late.
    // Credit the remaining work in proportion to the observed miss fraction.
    let benefit = progress + (1.0 - progress) * (1.0 - resident);
    // A wrong read consumes a transfer and may displace a needed resident.
    (benefit, 1.0 + resident)
}

/// A completed router projection. Each row has the native Metal stride.
pub(super) struct ForecastRows<'a> {
    /// Target backbone layer.
    pub(super) layer: usize,
    /// Lead in layers, with zero for the residual before attention.
    pub(super) depth: usize,
    /// Ranked expert IDs for each proposed row.
    pub(super) ids: &'a [[c_int; PREDICT as usize]],
    /// Router outputs in expert order.
    pub(super) logits: &'a [[f32; EXPERTS as usize]],
    /// Checkpoint correction added after the router activation.
    pub(super) bias: &'a [f32; EXPERTS as usize],
}

/// Scores for one row before top-k selection.
type ScoreRow = [f32; EXPERTS as usize];

/// Running moments fitting the final score to the early router projection.
#[derive(Clone, Copy, Default)]
struct ScoreFit {
    /// Mean early score.
    x: f32,
    /// Mean final score.
    y: f32,
    /// Sum of centered squares of early scores.
    xx: f32,
    /// Sum of centered cross-products of early and final scores.
    xy: f32,
}

impl ScoreFit {
    /// Computes a regularized regression with a unit slope as its prior.
    fn predict(self, x: f32) -> f32 {
        self.y + (x - self.x) * ((self.xy + 1.0) / (self.xx + 1.0))
    }

    /// Updates the centered moments once the target layer supplies the label.
    fn observe(&mut self, x: f32, y: f32, rate: f32) {
        let dx = x - self.x;
        self.x += dx * rate;
        self.y += (y - self.y) * rate;
        self.xx += dx * (x - self.x);
        self.xy += dx * (y - self.y);
    }
}

/// Corrections learned from the base row at a given layer and forecast distance.
#[derive(Default)]
struct ProjectionFit {
    /// Number of completed projection pairs.
    count: u64,
    /// Coefficients in expert ID order, allocated on first use.
    experts: Vec<ScoreFit>,
}

impl ProjectionFit {
    /// Every expert supplies a label, even when no transfer was attempted.
    fn observe(&mut self, early: &ScoreRow, target: &ScoreRow) {
        self.count += 1;
        let rate = (self.count as f32).recip();
        self.experts.resize(early.len(), ScoreFit::default());
        for ((fit, &x), &y) in self.experts.iter_mut().zip(early).zip(target) {
            fit.observe(x, y, rate);
        }
    }

    /// Selects transfers by adjusted score, preserving ascending expert ID on ties.
    fn rank(&self, raw: &ScoreRow, n: usize) -> PredictedRow {
        let mut row = PredictedRow {
            len: n,
            key: [f32::NEG_INFINITY; PICKS],
            ..Default::default()
        };
        // The router selects TOPK experts even when we consider fewer for transfer.
        const _: () = assert!(PICKS == TOPK as usize);
        let mut outside = f32::NEG_INFINITY;
        for (i, (&x, fit)) in raw.iter().zip(&self.experts).enumerate() {
            let score = fit.predict(x);
            if !score.is_finite() {
                continue;
            }
            if score <= row.key[PICKS - 1] {
                outside = outside.max(score);
                continue;
            }
            outside = outside.max(row.key[PICKS - 1]);
            let mut j = PICKS - 1;
            while j > 0 && score > row.key[j - 1] {
                row.key[j] = row.key[j - 1];
                row.id[j] = row.id[j - 1];
                j -= 1;
            }
            row.id[j] = i as c_int;
            row.key[j] = score;
        }
        if outside.is_finite() {
            let inside = row.key[PICKS - 1];
            row.boundary = Some(((inside + outside) * 0.5, inside - outside));
        }
        row
    }
}

thread_local! {
    /// Only completed observations are shared across passes.
    static PROJECTIONS: RefCell<[[ProjectionFit; DISTANCES]; LAYERS as usize]> =
        RefCell::new(core::array::from_fn(|_| core::array::from_fn(|_| ProjectionFit::default())));
}

/// Forecasts live on the current pass. Two slots cover the two future layers.
pub(super) struct ReadPlanner {
    /// Conditional demand signals for each row and lead.
    rows: [[RowHistory; FEW as usize]; DISTANCES],
    /// Forecast scores retained until the base token reaches the target layer.
    early: [[Option<ScoreRow>; DISTANCES]; DISTANCES],
}

impl ReadPlanner {
    /// No outstanding forecasts at the start of a pass.
    pub(super) fn new() -> Self {
        Self {
            rows: [[RowHistory::default(); FEW as usize]; DISTANCES],
            early: [[None; DISTANCES]; DISTANCES],
        }
    }

    /// Matches completed scores with earlier projections of the same input.
    pub(super) fn observe(&mut self, layer: usize, target: &ScoreRow) {
        PROJECTIONS.with_borrow_mut(|models| {
            for (slot, model) in self.early[layer % DISTANCES]
                .iter_mut()
                .zip(&mut models[layer])
            {
                if let Some(early) = slot.take() {
                    model.observe(&early, target);
                }
            }
        });
    }

    /// Keeps the current first-lead picks eligible during queue cancellation.
    pub(super) fn keep(&self, layer: usize, list: &mut [c_int]) {
        for (dst, row) in list
            .as_chunks_mut::<PICKS>()
            .0
            .iter_mut()
            .zip(&self.rows[layer % DISTANCES])
        {
            dst.copy_from_slice(&row.0[1].id);
        }
    }

    /// Retires only the layer for which the native router has supplied labels.
    pub(super) fn finish(&mut self, layer: usize, routes: &[c_int]) {
        GATES.with_borrow_mut(|models| {
            for (forecasts, row) in self.rows[layer % DISTANCES]
                .iter_mut()
                .zip(routes.as_chunks::<RT_ROW_INTS>().0)
            {
                forecasts.finish(layer, &row[..TOPK as usize], models);
            }
        });
    }

    /// Combines repeated requests across rows and returns the useful prefix in priority order.
    pub(super) fn select(
        &mut self,
        input: ForecastRows<'_>,
        counts: &ExpertStoreCounts,
        progress: f32,
        out: &mut [c_int],
        locate: impl Fn(c_int) -> ExpertPlace,
        mut protect: impl FnMut(c_int, f32),
    ) -> usize {
        let layer = input.layer;
        let depth = input.depth;
        let rows = input.ids.len();
        debug_assert_eq!(input.logits.len(), rows);
        let n = if depth == DISTANCES {
            AHEAD as usize
        } else {
            PICKS
        };
        let (benefit, waste) = transfer_costs(counts, progress);
        let mut chance = [0.0f32; EXPERTS as usize];
        let mut size = 0;
        GATES.with_borrow(|models| {
            for (i, forecasts) in self.rows[layer % DISTANCES]
                .iter_mut()
                .take(rows)
                .enumerate()
            {
                let mut row = PredictedRow::default();
                if depth != 0 {
                    let raw: ScoreRow =
                        core::array::from_fn(|e| router_score(input.logits[i][e]) + input.bias[e]);
                    if i == 0 {
                        self.early[layer % DISTANCES][depth - 1] = Some(raw);
                    }
                    PROJECTIONS.with_borrow(|projections| {
                        let fit = &projections[layer][depth - 1];
                        if fit.count > 0 {
                            row = fit.rank(&raw, n);
                        }
                    });
                }
                if row.len == 0 {
                    row.len = n;
                    for k in 0..n {
                        let expert = input.ids[i][k];
                        let e = expert as usize;
                        row.id[k] = expert;
                        row.key[k] = router_score(input.logits[i][e]) + input.bias[e];
                    }
                }
                forecasts.0[depth] = row;
                for k in 0..n {
                    let e = row.id[k];
                    let place = locate(e);
                    let x = forecasts.inputs(layer, depth, k);
                    let p = models[depth].estimate(&x);
                    if !p.is_finite() {
                        continue;
                    }
                    if place == ExpertPlace::InMemory {
                        if depth != 0 {
                            protect(e, p);
                        }
                        continue;
                    }
                    forecasts.0[depth].chance[k] = Some(p);
                    if place != ExpertPlace::OnSsd || p <= 0.0 {
                        continue;
                    }
                    let value = &mut chance[e as usize];
                    if *value == 0.0 {
                        out[size] = e;
                        size += 1;
                    }
                    // One copy serves every row that selects this expert.
                    *value += (1.0 - *value) * p;
                }
            }
        });
        out[..size].sort_unstable_by(|&a, &b| chance[b as usize].total_cmp(&chance[a as usize]));
        out[..size].partition_point(|&e| {
            let p = chance[e as usize];
            p * benefit >= (1.0 - p) * waste
        })
    }
}

/// Per-rank routing history for one prediction distance at a target layer.
#[derive(Default, Clone, Copy)]
struct PredictionHistory {
    /// Forecasts for experts that would require an SSD read at each rank.
    cold: [u64; AHEAD as usize],
    /// Times the corresponding prediction appeared in the row's selected experts.
    correct: [u64; AHEAD as usize],
}

impl PredictionHistory {
    /// Learns from every rank, even those that did not start an SSD read.
    fn observe(&mut self, forecast: &[c_int; AHEAD as usize], selected: &[c_int]) {
        for (rank, expert) in forecast.iter().enumerate() {
            if *expert >= 0 {
                self.cold[rank] += 1;
                self.correct[rank] += u64::from(selected.contains(expert));
            }
        }
    }

    /// Reads a prefix while useful predictions outnumber wasted reads at each rank.
    fn width(self) -> usize {
        self.correct
            .iter()
            .zip(self.cold)
            .take_while(|&(&hits, cold)| hits >= cold - hits)
            .count()
    }
}

/// The router forecasts the next two layers.
pub(super) const DISTANCES: usize = 2;
thread_local! {
    /// Observations shared by completed passes on this engine thread.
    static PREDICTION_HISTORY: RefCell<[[PredictionHistory; DISTANCES]; LAYERS as usize]> =
        RefCell::new([[PredictionHistory::default(); DISTANCES]; LAYERS as usize]);
}

/// Starts each checkpoint with no prediction history.
pub(super) fn reset_predictions() {
    clear_route_history();
    VERIFY_TRAFFIC.with_borrow_mut(|t| *t = VerificationTraffic::default());
    GATES.with_borrow_mut(|models| *models = [const { Gate::NEW }; STAGES]);
    PROJECTIONS.with_borrow_mut(|models| {
        for model in models.iter_mut().flatten() {
            *model = ProjectionFit::default();
        }
    });
    PREDICTION_HISTORY.with_borrow_mut(|h| h.fill([PredictionHistory::default(); DISTANCES]));
}

/// Forecasts stay on the current pass's stack until their target layer runs.
type Forecast = [[c_int; AHEAD as usize]; FEW as usize];

/// Scores the pending forecasts and saves this layer's predictions for the next two layers.
pub(super) fn track_predictions(
    pending: &mut [[Option<Forecast>; DISTANCES]; DISTANCES],
    layer: usize,
    rows: usize,
    routes: &[c_int],
    predicted: &[c_int],
    fast: &[u8],
    resident: impl Fn(c_int, c_int) -> bool,
) {
    let slot = layer % DISTANCES;
    PREDICTION_HISTORY.with_borrow_mut(|scores| {
        for (depth, entry) in pending[slot].iter_mut().enumerate() {
            if let Some(forecast) = entry.take() {
                for (row, selected) in forecast
                    .iter()
                    .zip(routes.as_chunks::<RT_ROW_INTS>().0)
                    .take(rows)
                {
                    scores[layer][depth].observe(row, &selected[..TOPK as usize]);
                }
            }
        }
    });
    for (depth, &reachable) in fast.iter().skip(layer + 1).take(DISTANCES).enumerate() {
        let target = layer + depth + 1;
        if reachable == 0 {
            let forecast =
                pending[target % DISTANCES][depth].insert([[0; AHEAD as usize]; FEW as usize]);
            for (i, row) in forecast.iter_mut().take(rows).enumerate() {
                let offset = (depth * rows + i) * PREDICT as usize;
                for (rank, entry) in row.iter_mut().enumerate() {
                    let expert = predicted[offset + rank];
                    // Resident predictions cost no I/O and would bias the hit rate.
                    *entry = if resident(target as c_int, expert) {
                        -1
                    } else {
                        expert
                    };
                }
            }
        }
    }
}

/// Rank limit for the approximate or traced routing path.
pub(super) fn prediction_width(layer: usize, depth: usize) -> usize {
    PREDICTION_HISTORY.with_borrow(|h| h[layer][depth].width())
}

/// Reserves bandwidth for nearer requests when previous predictions missed.
pub(super) fn distant_budget(rows: usize, stats: &ExpertStoreCounts) -> usize {
    let completed = stats.prefetches.saturating_sub(stats.cancelled);
    let capacity = rows * AHEAD as usize;
    if completed == 0 {
        return capacity;
    }
    // Late hits still help but the remaining pieces compete with on-demand reads.
    let ready = stats.prefetch_hits.saturating_sub(stats.late);
    let useful = (stats.prefetch_hits + ready).min(2 * completed);
    (capacity as u64 * useful).div_ceil(2 * completed) as usize
}

/// Cold experts introduced by each additional verification row.
#[derive(Clone, Copy, Default)]
struct VerificationTraffic {
    /// Distinct uncached experts first seen at each row.
    cold: [u64; FEW as usize],
    /// Layer observations containing each row.
    samples: [u64; FEW as usize],
}

impl VerificationTraffic {
    /// Adds a layer's marginal requests without counting shared experts twice.
    fn observe(&mut self, cold: &[u32]) {
        for (i, &extra) in cold.iter().enumerate() {
            self.cold[i] += u64::from(extra);
            self.samples[i] += 1;
        }
    }

    /// Forecasts the added wait per row. New positions start with the base row's demand.
    fn seconds(&self, stats: &ExpertStoreCounts) -> [f64; FEW as usize] {
        let requests = (stats.misses + stats.prefetch_hits).max(1);
        let per_read = stats.read_s / requests as f64;
        core::array::from_fn(|i| {
            let mut k = i + 1;
            if k >= self.samples.len() || self.samples[k] == 0 {
                k = 0;
            }
            f64::from(LAYERS) * self.cold[k] as f64 * per_read / self.samples[k].max(1) as f64
        })
    }
}

thread_local! {
    /// Only aggregate costs survive verification.
    static VERIFY_TRAFFIC: RefCell<VerificationTraffic> = RefCell::new(VerificationTraffic::default());
}

/// Records each cold expert once, at the first verification row that needs it.
pub(super) fn observe_verification(cold: &[u32]) {
    VERIFY_TRAFFIC.with_borrow_mut(|t| t.observe(cold));
}

/// Estimates the incremental read time for each additional draft.
pub(super) fn verification_seconds(counts: &ExpertStoreCounts) -> [f64; FEW as usize] {
    VERIFY_TRAFFIC.with_borrow(|t| t.seconds(counts))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a verified prefix can extend reuse history. Missing layer data invalidates it.
    #[test]
    fn speculative_history_excludes_rejected_rows() {
        reset_predictions();
        let mut steps = [[1; LAYERS as usize]; FEW as usize];
        let ids = core::array::from_fn(|r| [[r as u16; TOPK as usize]; LAYERS as usize]);
        let slots = (TOPK * LAYERS) as usize;
        remember_routes(4, 20, 1, &steps, &ids, slots);
        accept_routes(4, 20, 1, 2);
        remember_routes(4, 22, 2, &steps, &ids, slots);
        NEIGHBORS.with_borrow(|cache| {
            assert_eq!(cache.previous.len(), 2);
            assert_eq!(cache.previous[0][0], 0);
            assert_eq!(cache.previous[1][0], 1);
        });
        accept_routes(4, 22, 2, 2);
        steps[0].fill(2);
        remember_routes(4, 24, 3, &steps, &ids, slots);
        NEIGHBORS.with_borrow(|cache| assert!(cache.previous.is_empty()));
    }

    /// The far forecast considers three transfers but compares the sixth and seventh scores.
    #[test]
    fn transfer_width_does_not_change_the_router_boundary() {
        let mut fit = ProjectionFit::default();
        let mut scores = [0.0; EXPERTS as usize];
        scores[..7].copy_from_slice(&[7.0, 5.0, 6.0, 3.0, 4.0, 1.0, 2.0]);
        fit.observe(&scores, &scores);
        let row = fit.rank(&scores, AHEAD as usize);
        assert_eq!(&row.id[..row.len], &[0, 2, 1]);
        assert_eq!(row.boundary, Some((1.5, 1.0)));
        scores[5] = 2.0;
        assert_eq!(fit.rank(&scores, PICKS).boundary, Some((2.0, 0.0)));
    }

    /// Confirmed rank errors affect only future forecasts of that layer and distance.
    #[test]
    fn projection_uses_only_completed_labels() {
        let mut fit = ProjectionFit::default();
        let mut x = [0.0; EXPERTS as usize];
        let mut y = x;
        x[4] = 2.0;
        y[3] = 3.0;
        fit.observe(&x, &y);
        assert_eq!(fit.rank(&x, 1).id[0], 3);
        x[4] = 8.0;
        assert_eq!(fit.rank(&x, 1).id[0], 4);
        assert_eq!(ScoreFit::default().predict(0.75), 0.75);
    }

    /// One transfer serves multiple rows. Existing and pending copies are not queued again.
    #[test]
    fn shared_forecasts_take_one_transfer_and_keep_residents() {
        reset_predictions();
        let mut planner = ReadPlanner::new();
        let mut ids = [[0; PREDICT as usize]; 2];
        ids[0][..3].copy_from_slice(&[4, 1, 2]);
        ids[1][..3].copy_from_slice(&[3, 5, 1]);
        let logits = [[0.0; EXPERTS as usize]; 2];
        let mut out = [0; 2 * AHEAD as usize];
        let mut protected = Vec::new();
        let size = planner.select(
            ForecastRows {
                layer: 2,
                depth: DISTANCES,
                ids: &ids,
                logits: &logits,
                bias: &[0.0; EXPERTS as usize],
            },
            &ExpertStoreCounts::default(),
            1.0,
            &mut out,
            |e| match e {
                3 => ExpertPlace::InMemory,
                4 => ExpertPlace::BeingReadAhead,
                _ => ExpertPlace::OnSsd,
            },
            |e, _| protected.push(e),
        );
        assert_eq!(size, 3);
        assert_eq!(out[0], 1);
        out[1..size].sort_unstable();
        assert_eq!(&out[1..size], &[2, 5]);
        assert_eq!(protected, [3]);
    }

    /// Match the literal sum even when windows overlap or wrap the history.
    #[test]
    fn overlapping_route_votes_match_individual_windows() {
        let mut recent = RouteNeighbors::default();
        let page = DS_KV_PAGE_TOKENS as usize;
        for step in 0..(page + 7) {
            let set =
                core::array::from_fn(|i| ((step * 37 + i) % (LAYERS * EXPERTS) as usize) as u16);
            recent.push(set);
        }
        for ahead in [1, 2, 7, 34, page / 2] {
            let set = recent.previous[ahead];
            recent.update(set, ahead * set.len());
            let mut want = vec![0; (LAYERS * EXPERTS) as usize];
            for &(_, start) in recent.matches.iter().take(ahead) {
                for row in recent.previous.range(start + 1..=start + ahead) {
                    for &id in row {
                        want[id as usize] += 1u16;
                    }
                }
            }
            assert_eq!(recent.credit, want);
        }
    }

    /// Only an earlier complete match may supply an expected continuation.
    #[test]
    fn reuse_votes_do_not_cross_streams() {
        let mut recent = RouteNeighbors::default();
        let first: RouteSet = core::array::from_fn(|i| i as u16);
        let second: RouteSet = core::array::from_fn(|i| (i + first.len()) as u16);
        assert!(!recent.begin(7, 0, 1));
        for (step, set) in [first, second, first].into_iter().enumerate() {
            assert!(recent.begin(7, step as c_int + 1, step as u64 + 2));
            recent.update(set, first.len());
        }
        assert_eq!(recent.credit[first[0] as usize], 0);
        assert_eq!(recent.credit[second[0] as usize], 1);
        assert!(!recent.begin(8, 4, 5));
        assert!(recent.previous.is_empty() && recent.credit.is_empty());
        assert!(!recent.begin(8, 6, 6));
        assert!(!recent.begin(8, 7, 9));
        recent.update(second, first.len());
        assert!(recent.credit.is_empty());
    }

    /// Cold requests value early queueing. Repeated hits raise the cost of displacement.
    #[test]
    fn cold_reads_and_evictions_change_the_forecast_price() {
        let mut counts = ExpertStoreCounts::default();
        assert_eq!(transfer_costs(&counts, 0.0), (1.0, 1.0));
        counts.hits = 2;
        assert_eq!(transfer_costs(&counts, 0.0), (0.0, 2.0));
        counts.prefetch_hits = 1;
        counts.misses = 1;
        assert_eq!(transfer_costs(&counts, 0.5), (0.75, 1.5));
        assert_eq!(transfer_costs(&counts, 1.0), (1.0, 1.5));
    }

    /// A forecast cannot use the later router, and a later row cannot train it.
    #[test]
    fn prefetch_labels_follow_the_target_row() {
        let mut row = RowHistory::default();
        row.0[2].len = 2;
        row.0[2].id[..2].copy_from_slice(&[13, 2]);
        row.0[1].len = 1;
        row.0[1].id[0] = 13;
        row.0[0].len = 1;
        row.0[0].id[0] = 2;
        assert_eq!(row.inputs(7, 2, 1).ranks, [0, 0]);
        assert_eq!(row.inputs(7, 1, 0).ranks, [0, 1]);
        assert_eq!(row.inputs(7, 0, 0).ranks, [0, 2]);
        let mut models = [const { Gate::NEW }; STAGES];
        let x = row.inputs(7, 1, 0);
        let start = models[1].estimate(&x);
        row.0[1].chance[0] = Some(start);
        let mut rejected = row;
        let mut other = models.clone();
        row.finish(7, &[13], &mut models);
        rejected.finish(7, &[2], &mut other);
        assert!(models[1].estimate(&x) > start);
        assert!(other[1].estimate(&x) < start);
        assert_eq!(models[2].estimate(&x), start);
        assert!(row.0.iter().all(|item| item.len == 0));
        let trained = models[1].estimate(&x);
        row.finish(7, &[2], &mut models);
        assert_eq!(models[1].estimate(&x), trained);
    }

    /// Equal ranks can earn opposite corrections without crossing layers.
    #[test]
    fn expert_forecast_corrections_stay_in_their_layer() {
        let mut gate = Gate::NEW;
        let mut row = RowHistory::default();
        row.0[1].len = 1;
        let first = row.inputs(0, 1, 0);
        row.0[1].id[0] = EXPERTS - 1;
        let last = row.inputs(0, 1, 0);
        let other = row.inputs(LAYERS as usize - 1, 1, 0);
        let unseen = gate.estimate(&first);
        gate.observe(&first, unseen, true);
        gate.observe(&last, unseen, false);
        assert!(gate.estimate(&first) > gate.estimate(&other));
        assert!(gate.estimate(&last) < gate.estimate(&other));
        row.0[1].id[0] = 0;
        assert_eq!(
            gate.estimate(&other),
            gate.estimate(&row.inputs(LAYERS as usize - 1, 1, 0))
        );
    }

    /// The estimate uses only measurements containing the requested draft position.
    #[test]
    fn verification_cost_tracks_shared_experts_and_partial_batches() {
        let mut demand = VerificationTraffic::default();
        demand.observe(&[2, 1, 0]);
        demand.observe(&[4, 3]);
        let stats = ExpertStoreCounts {
            misses: 2,
            prefetch_hits: 2,
            read_s: 1.0,
            ..Default::default()
        };
        let costs = demand.seconds(&stats);
        let unit = f64::from(LAYERS) / 4.0;
        assert_eq!(costs[0], 2.0 * unit);
        assert_eq!(costs[1], 0.0);
        assert_eq!(costs[2], 3.0 * unit);
        assert_eq!(demand.seconds(&ExpertStoreCounts::default())[0], 0.0);
    }

    /// The same rank can be reliable at one layer and recover at another.
    #[test]
    fn prediction_width_follows_each_layers_routes() {
        let mut a = PredictionHistory::default();
        let mut b = PredictionHistory::default();
        let forecast = [7, 9, 1];
        a.observe(&forecast, &[1, 9, 7]);
        b.observe(&forecast, &[7, 2, 3]);
        assert_eq!(a.width(), 3);
        assert_eq!(b.width(), 1);
        b.observe(&[-1, -1, -1], &[7, 9, 1]);
        assert_eq!(b.width(), 1);
        b.observe(&forecast, &[7, 9, 0]);
        assert_eq!(b.width(), 2);
    }

    /// Only completed predictions contribute to the bandwidth estimate.
    #[test]
    fn distant_prefetch_tracks_use_and_lateness() {
        let mut stats = ExpertStoreCounts::default();
        let capacity = distant_budget(2, &stats);
        stats.prefetches = 20;
        stats.cancelled = 10;
        stats.prefetch_hits = 10;
        assert_eq!(distant_budget(2, &stats), capacity);
        stats.late = 10;
        assert_eq!(distant_budget(2, &stats), capacity.div_ceil(2));
        stats.prefetch_hits = 0;
        stats.late = 0;
        assert_eq!(distant_budget(2, &stats), 0);
    }
}
