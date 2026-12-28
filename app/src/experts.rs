//! Expert routes grouped by layer and by the source of each weight.
use super::*;
#[cfg(any(test, feature = "snapshots"))]
use std::time::Duration;

/// Resolution and pacing of the simulated sample.
#[cfg(any(test, feature = "snapshots"))]
#[derive(Default, Deserialize)]
pub struct Simulation {
    /// Sampled transformer layers.
    layers: usize,
    /// Experts in each displayed layer.
    columns: usize,
    /// Distinct routes per token and layer.
    picks: usize,
    /// Delay between simulated tokens.
    interval_ms: u64,
    /// Starting token in the request.
    first_token: usize,
}
/// One of the availability buckets used in the legend.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Route {
    /// No activation here.
    Idle,
    /// Recently selected.
    Trail,
    /// Already in the cache.
    Hit,
    /// Pulled into the cache early.
    Ahead,
    /// Arrived after the request.
    Late,
    /// The runtime substituted an expert.
    Substitute,
    /// A read from the SSD.
    Disk,
}
impl Route {
    /// Keep historical samples quiet and reserve warm ink for a delayed read.
    fn ink(self, colors: Colors) -> u32 {
        match self {
            Self::Idle => colors.rule_color,
            Self::Trail => blend(colors.rule_color, colors.middle, SECONDARY_ALPHA),
            Self::Hit => colors.ink,
            Self::Ahead => colors.middle,
            Self::Late => colors.wait,
            Self::Substitute => colors.error,
            Self::Disk => colors.faint,
        }
    }
}
#[cfg(any(test, feature = "snapshots"))]
impl Simulation {
    /// Vary the phase and stride across layers while keeping exactly the requested number of picks.
    fn frame(&self, token: usize) -> Vec<Route> {
        let mut cells = vec![Route::Idle; self.columns * self.layers];
        // Odd strides visit every column of a power-of-two grid before repeating.
        for layer in 0..self.layers {
            for age in (0..=2).rev() {
                let step = (token - age) % self.columns;
                let phase = step * (layer * 2 + 1) + layer * layer;
                for slot in 0..self.picks {
                    let col = (phase + slot * (layer * 4 + 11)) % self.columns;
                    let bin = (col * 7 + layer * 5 + step * 13 + slot) % 31;
                    cells[layer * self.columns + col] = if age > 0 {
                        Route::Trail
                    } else {
                        match bin {
                            0 => Route::Late,
                            1..=4 => Route::Ahead,
                            _ => Route::Hit,
                        }
                    };
                }
            }
        }
        cells
    }
}
/// Pause and step never create a repeating background task.
#[derive(Default)]
pub struct Playback {
    /// Number of steps since entering the simulation.
    #[cfg(any(test, feature = "snapshots"))]
    pub step: usize,
    /// Explicit pause state.
    #[cfg(any(test, feature = "snapshots"))]
    pub paused: bool,
    /// When the active view should wake for its next sample.
    pub next: Option<Instant>,
}
#[cfg(any(test, feature = "snapshots"))]
impl Playback {
    /// Only the visible, unpaused expert view owns a deadline.
    pub fn advance(&mut self, now: Instant, playing: bool) {
        if !playing || self.paused {
            self.next = None;
            return;
        }
        if self.next.is_some_and(|at| now >= at) {
            self.step += 1;
            self.next = None
        }
        self.next
            .get_or_insert(now + Duration::from_millis(simulation::samples().experts.interval_ms));
    }
}
/// Sources in wire order, separate from idle cells and older trails.
const SOURCES: [Route; 5] = [
    Route::Hit,
    Route::Ahead,
    Route::Late,
    Route::Substitute,
    Route::Disk,
];
/// Count events independently of the unique cells visible in the picture.
struct Snapshot {
    /// Per-token records in this report.
    tokens: usize,
    /// Latest picks of each active request, plus older trails.
    cells: Vec<Route>,
    /// Picks across every reported token by routed layer and source.
    layers: Vec<[usize; 5]>,
}
impl Snapshot {
    /// Include repeated picks of the same expert.
    fn counts(&self) -> [usize; 5] {
        self.layers.iter().fold([0; 5], |mut sum, counts| {
            for (a, n) in sum.iter_mut().zip(counts) {
                *a += n;
            }
            sum
        })
    }
    /// Mock frames show the source of the current token only.
    #[cfg(any(test, feature = "snapshots"))]
    fn sample(sim: &Simulation, token: usize) -> Self {
        let cells = sim.frame(token);
        let layers = cells
            .chunks_exact(sim.columns)
            .map(|row| SOURCES.map(|kind| row.iter().filter(|&&r| r == kind).count()))
            .collect();
        Self {
            tokens: 1,
            cells,
            layers,
        }
    }
}

/// The highest reported source code wins a grid tie regardless of request order.
fn snapshot(
    requests: &[eremite_core::view::status::Request],
    layers: usize,
    columns: usize,
    picks: usize,
) -> Snapshot {
    let mut cells = vec![Route::Idle; layers * columns];
    let mut counts = vec![[0; 5]; layers];
    let mut tokens = 0;
    for request in requests {
        for (age, route) in request.routes.iter().rev().enumerate() {
            tokens += 1;
            for (slot, (&id, &source)) in route
                .experts
                .iter()
                .zip(&route.sources)
                .take(layers * picks)
                .enumerate()
            {
                let Some(&kind) = SOURCES.get(source as usize) else {
                    continue;
                };
                if id as usize >= columns {
                    continue;
                }
                let layer = slot / picks;
                counts[layer][source as usize] += 1;
                let cell = &mut cells[layer * columns + id as usize];
                *cell = (*cell).max(if age == 0 { kind } else { Route::Trail });
            }
        }
    }
    Snapshot {
        tokens,
        cells,
        layers: counts,
    }
}
impl Desktop {
    /// Draw current cells and the breakdown of all reported picks in one canvas.
    pub fn expert_view(&self, w: f32, h: f32, model: usize, cx: &Context<Self>) -> Div {
        let m = ui();
        let pad = m.margin;
        let measured = self.served(model);
        let (layers, columns, picture, previous, mix) = if let Some(served) = measured {
            let status = &served.status;
            let counts = &status.engine_counters;
            let layers = counts.routed_layers as usize;
            let columns = counts.experts_per_layer as usize;
            let picks = (counts.experts_per_row as usize)
                .checked_div(layers)
                .unwrap_or(0);
            let total = layers.saturating_mul(columns);
            // Bound the grid from untrusted response dimensions.
            if picks == 0 || total == 0 || total > 1_048_576 {
                return self.card([0., 0., w, h]).child(text(
                    [pad, m.small, w - 2. * pad, m.row],
                    "No routed experts reported",
                    m.body,
                    self.colors.sub,
                ));
            }
            (
                layers,
                columns,
                snapshot(&status.requests, layers, columns, picks),
                Vec::<Route>::new(),
                1.,
            )
        } else {
            #[cfg(any(test, feature = "snapshots"))]
            {
                let sim = &simulation::samples().experts;
                let token = sim.first_token + self.routes.step;
                let goal = f32::from(self.routes.step % 2 == 1);
                let progress = self.motion.selection("route-sample", goal);
                (
                    sim.layers,
                    sim.columns,
                    Snapshot::sample(sim, token),
                    sim.frame(token.saturating_sub(1)),
                    1. - (goal - progress).abs(),
                )
            }
            #[cfg(not(any(test, feature = "snapshots")))]
            return self.card([0., 0., w, h]);
        };
        let counts = picture.counts();
        let [hit, ahead, late, _, _] = counts;
        let all = counts.into_iter().sum::<usize>();
        let Snapshot {
            cells: active,
            layers: bars,
            tokens,
        } = picture;
        let title = "Expert routes".to_owned();
        #[cfg(any(test, feature = "snapshots"))]
        let title = if measured.is_some() {
            title
        } else {
            format!(
                "Token {}",
                simulation::samples().experts.first_token + self.routes.step
            )
        };
        let mut root = self
            .card([0., 0., w, h])
            .children(replay::watch("experts"))
            .child(strong(
                [pad, m.margin, m.expert_title(w), m.control],
                title,
                m.heading,
                self.colors.ink,
            ));
        #[cfg(any(test, feature = "snapshots"))]
        if measured.is_none() {
            let paused = self.routes.paused || self.d.reduced;
            let button = m.short_action();
            let right = m.corner(w, button)[0];
            if !self.d.reduced {
                root = root.child(self.button(
                    [right, m.margin, button, m.control],
                    ("play", 0),
                    if paused { "Resume" } else { "Pause" },
                    false,
                    |s, _| s.routes.paused = !s.routes.paused,
                    cx,
                ))
            }
            let x = if self.d.reduced {
                right
            } else {
                right - button - m.gap
            };
            root = root.child(self.button(
                [x, m.margin, button, m.control],
                ("next", 0),
                "Step",
                false,
                |s, _| {
                    s.routes.paused = true;
                    s.routes.step += 1
                },
                cx,
            ));
            let sw = self.d.switch_width();
            let toggle = ("reduce", 0);
            let toggled = self.d.reduced;
            let node = place(
                x - m.long_action(),
                m.margin,
                m.long_action() - m.gap,
                m.control,
            )
            .child(text(
                [0., 0., m.long_action() - m.gap - sw, m.control],
                "Reduce motion",
                m.caption,
                self.colors.sub,
            ))
            .child(self.motion.switch(
                "expert-reduce",
                &self.paint,
                [m.long_action() - m.gap - sw, 0., sw, m.control],
                toggled,
                self.cues.values(toggle).0,
            ));
            root = root.child(
                self.hit(
                    node,
                    toggle,
                    "Reduce motion",
                    |s, _| s.d.reduced = !s.d.reduced,
                    cx,
                )
                .aria_toggled(if toggled {
                    gpui::Toggled::True
                } else {
                    gpui::Toggled::False
                }),
            );
        }
        let metrics = [
            (
                "In-memory %",
                if all == 0 {
                    "—".into()
                } else {
                    format!("{:.1}%", 100. * hit as f32 / all as f32)
                },
            ),
            ("In memory", hit.to_string()),
            ("Read ahead", ahead.to_string()),
            ("Late", late.to_string()),
        ];
        let span = (w - 2. * pad) / metrics.len() as f32;
        for (i, (label, value)) in metrics.into_iter().enumerate() {
            let x = pad + i as f32 * span;
            root = root
                .child(text(
                    [x, m.band, span, m.line],
                    label,
                    m.caption,
                    self.colors.sub,
                ))
                .child(strong(
                    [x, m.band + m.line, span, m.control],
                    value,
                    m.title,
                    self.colors.ink,
                ))
        }
        let left = pad + m.row;
        let top = 2. * m.band + m.line + m.line;
        let bar_w = m.breakdown_width(w - left - pad);
        let grid_w = w - left - pad - bar_w - m.small;
        let pitch = grid_w / columns as f32;
        root = root.child(text(
            [left + grid_w + m.small, top - m.line, bar_w, m.line],
            "Source",
            m.meta,
            self.colors.sub,
        ));
        let row = (h - top - m.band) / layers as f32;
        let gap = (pitch * CELL_GUTTER).min(m.unit);
        let cell_h = (row - gap.min(row * CELL_GUTTER)).min(pitch * CELL_ASPECT);
        for col in (0..columns).step_by(((m.row / pitch).ceil() as usize).max(MIN_EXPERT_STRIDE)) {
            root = root.child(text(
                [left + col as f32 * pitch, top - m.line, m.row, m.line],
                col.to_string(),
                m.meta,
                self.colors.sub,
            ));
        }
        for i in (0..layers).step_by((m.meta / row).ceil().max(1.) as usize) {
            root = root.child(text(
                [pad, top + i as f32 * row, m.row, row],
                format!("L{i}"),
                m.meta,
                self.colors.sub,
            ));
        }
        // Paint one batched grid, keeping the scene independent of the number of GPUI controls.
        let colors = self.colors;
        let radius = self.d.radius((pitch - gap).min(cell_h));
        let grid = gpui::canvas(
            |_, _, _| (),
            move |b, _, win, _| {
                for (i, counts) in bars.iter().enumerate() {
                    let total = counts.iter().sum::<usize>();
                    let x = b.left() + px(grid_w + m.small);
                    let y = b.top() + px(i as f32 * row + (row - cell_h) / 2.);
                    let portions = std::array::from_fn::<_, 5, _>(|i| {
                        (
                            counts[i] as f32 / total.max(1) as f32,
                            SOURCES[i].ink(colors),
                        )
                    });
                    eremite_gpui::meter::paint_distribution(
                        win,
                        Bounds::new(point(x, y), size(px(bar_w), px(cell_h))),
                        &portions,
                        colors.rule_color,
                    );
                }
                for (i, current) in active.iter().enumerate() {
                    let x = (i % columns) as f32 * pitch;
                    let y = (i / columns) as f32 * row + (row - cell_h) / 2.;
                    let bounds = Bounds::new(
                        point(b.left() + px(x), b.top() + px(y)),
                        size(px(pitch - gap), px(cell_h)),
                    );
                    win.paint_quad(
                        gpui::fill(
                            bounds,
                            rgb(previous.get(i).map_or_else(
                                || current.ink(colors),
                                |p| blend(p.ink(colors), current.ink(colors), mix),
                            )),
                        )
                        .corner_radii(px(radius)),
                    )
                }
            },
        )
        .absolute()
        .left(px(left))
        .top(px(top))
        .w(px(w - left - pad))
        .h(px(row * layers as f32));
        root = root.child(grid);
        let legend = [
            ("In memory", Route::Hit),
            ("Read ahead", Route::Ahead),
            ("Late", Route::Late),
            ("Recent", Route::Trail),
            ("Substituted", Route::Substitute),
            ("SSD", Route::Disk),
        ];
        let span = (w - 2. * pad) / legend.len() as f32;
        for (i, (label, kind)) in legend.into_iter().enumerate() {
            let x = pad + i as f32 * span;
            let y = h - m.band / 2.;
            root = root
                .child(dot(x + m.unit, y, m.small, kind.ink(colors)))
                .child(text(
                    [x + pad, y - m.line / 2., span - pad, m.line],
                    label,
                    m.caption,
                    self.colors.sub,
                ));
        }
        let key = ("expert-info", 0usize);
        let info = place(pad + m.expert_title(w), m.margin, m.control, m.control)
            .id(key)
            .child(
                strong(
                    [0., 0., m.control, m.control],
                    "ⓘ",
                    m.heading,
                    self.colors.sub,
                )
                .justify_center(),
            )
            .aria_label("What the expert counts and layer bars measure");
        root = root.child(eremite_gpui::motion::feedback(
            info,
            key,
            |s| &mut s.cues,
            cx,
        ));
        let alpha = self.cues.values(key).0;
        if alpha > 0. {
            let scope = if measured.is_some() {
                format!("{tokens} token records across active requests")
            } else {
                "Current simulation token".to_owned()
            };
            let width = m.hint_width(w - 2. * pad);
            let lines = [
                scope.as_str(),
                "Counts and bars include repeated picks. Each bar is one layer.",
                "Share = in-memory picks divided by all reported picks.",
                "Grid = latest token per request. Faint cells are older picks.",
                "Overlaps use the last matching source in the legend.",
            ];
            let height = 2. * m.small + lines.len() as f32 * m.line;
            let mut help = self.paint.wash(
                [pad, m.band, width, height],
                self.d.radius(m.control),
                self.colors.ink,
                1.,
            );
            for (i, line) in lines.into_iter().enumerate() {
                help = help.child(text(
                    [
                        m.small,
                        m.small + i as f32 * m.line,
                        width - 2. * m.small,
                        m.line,
                    ],
                    line.to_owned(),
                    m.caption,
                    self.colors.surface,
                ));
            }
            root = root.child(help.opacity(alpha));
        }
        root
    }
}

/// Verify sample pacing and the activation budget for each layer.
#[cfg(test)]
mod tests {
    use super::*;
    /// Two requests can pick the same expert in several consecutive tokens.
    #[test]
    fn repeated_picks_count_each_route_in_the_reported_window() {
        use eremite_core::view::status::{Request, Route as Sample};
        let request = Request {
            generated_tokens: 200,
            routes: vec![
                Sample {
                    experts: vec![0],
                    sources: vec![1],
                },
                Sample {
                    experts: vec![0],
                    sources: vec![0],
                },
            ],
            ..Default::default()
        };
        let report = snapshot(&[request.clone(), request], 1, 2, 1);
        assert_eq!((report.tokens, report.counts()[0]), (4, 2));
        assert_eq!(report.layers, [[2, 2, 0, 0, 0]]);
        assert!(report.cells == [Route::Hit, Route::Idle]);
    }
    /// Unknown source codes, invalid IDs and surplus layers must not add picks.
    #[test]
    fn layer_counts_are_independent_of_request_order() {
        use eremite_core::view::status::{Request, Route as Sample};
        let make = |codes: Vec<u8>| Request {
            routes: vec![Sample {
                experts: vec![0, 1, 1, 9, 0],
                sources: codes,
            }],
            ..Default::default()
        };
        let first = make(vec![2, 3, 4, 1, 1]);
        let second = make(vec![1, 1, 99, 0, 0]);
        let a = snapshot(&[first.clone(), second.clone()], 2, 2, 2);
        let b = snapshot(&[second, first], 2, 2, 2);
        assert!(a.cells == b.cells);
        assert_eq!(a.layers, [[0, 2, 1, 1, 0], [0, 0, 0, 0, 1]]);
    }
    /// Pause and resume at the next playback interval.
    #[test]
    fn playback_resumes_without_skipping_tokens() {
        let mut player = Playback::default();
        let now = Instant::now();
        player.advance(now, true);
        let due = player.next.unwrap();
        player.advance(due, true);
        assert_eq!(player.step, 1);
        player.advance(due, false);
        assert!(player.next.is_none());
        player.advance(due + Duration::from_secs(60), true);
        assert_eq!(player.step, 1);
    }
    /// Counts in the legend come from the same routes as the grid.
    #[test]
    fn each_frame_has_distinct_routes_per_layer() {
        let sample = &simulation::samples().experts;
        for step in 0..sample.columns {
            let frame = sample.frame(sample.first_token + step);
            assert!(frame != sample.frame(sample.first_token + step + 1));
            for cells in frame.chunks_exact(sample.columns) {
                assert_eq!(
                    cells
                        .iter()
                        .filter(|cell| matches!(cell, Route::Hit | Route::Late | Route::Ahead))
                        .count(),
                    sample.picks
                );
            }
        }
    }
}
