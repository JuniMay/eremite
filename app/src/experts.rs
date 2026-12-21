//! An illustrative, deterministic expert trace. No inference is performed.
use super::*;
use std::time::Duration;

/// Resolution and pacing of the simulated sample.
#[derive(Deserialize)]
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
#[derive(Clone, Copy, PartialEq, Eq)]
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
}
impl Route {
    /// Keep historical samples quiet and reserve warm ink for a delayed read.
    fn ink(self, colors: Colors) -> u32 {
        match self {
            Self::Idle => colors.rule_color,
            Self::Trail => blend(colors.rule_color, colors.middle, 0.4),
            Self::Hit => colors.ink,
            Self::Ahead => colors.middle,
            Self::Late => colors.wait,
        }
    }
}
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
    pub step: usize,
    /// Explicit pause state.
    pub paused: bool,
    /// When the active view should wake for its next sample.
    pub next: Option<Instant>,
}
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
            .get_or_insert(now + Duration::from_millis(data().experts.interval_ms));
    }
}
impl Desktop {
    /// Show a moving matrix and counters computed from the same simulated token.
    pub fn expert_view(&self, w: f32, h: f32, cx: &Context<Self>) -> Div {
        let m = ui();
        let pad = m.inset;
        let sim = &data().experts;
        let token = sim.first_token + self.routes.step;
        let active = sim.frame(token);
        let previous = sim.frame(token.saturating_sub(1));
        let goal = f32::from(self.routes.step % 2 == 1);
        let progress = self.motion.selection("route-sample", goal);
        let mix = 1. - (goal - progress).abs();
        let count = |kind| active.iter().filter(|&&v| v == kind).count();
        let hit = count(Route::Hit);
        let all = sim.layers * sim.picks;
        let paused = self.routes.paused || self.d.reduced;
        let mut root = self
            .framed([0., 0., w, h], Rim::Action, Rim::Plain)
            .children(replay::watch("experts"))
            .child(strong(
                [pad, m.small, w * 0.45, m.control],
                format!("Token {token}"),
                m.heading,
                self.colors.ink,
            ));
        let button = m.control * 2.5;
        let right = m.corner(w, button)[0];
        if !self.d.reduced {
            root = root.child(self.button(
                [right, m.small, button, m.control],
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
            [x, m.small, button, m.control],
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
            x - 5. * m.control,
            m.small,
            5. * m.control - m.gap,
            m.control,
        )
        .child(text(
            [0., 0., 3.4 * m.control, m.control],
            "Reduce motion",
            m.caption,
            self.colors.sub,
        ))
        .child(self.motion.switch(
            "expert-reduce",
            &self.paint,
            [3.4 * m.control, 0., sw, m.control],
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
        let metrics = [
            (
                "Cache hit",
                format!("{:.1}%", 100. * hit as f32 / all as f32),
            ),
            ("In memory", hit.to_string()),
            ("Read ahead", count(Route::Ahead).to_string()),
            ("Late", count(Route::Late).to_string()),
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
        let pitch = (w - left - pad) / sim.columns as f32;
        let row = (h - top - m.band) / sim.layers as f32;
        let gap = (pitch / 4.).min(m.unit);
        let cell_h = (row - gap).min(pitch * 1.5);
        for col in (0..sim.columns).step_by(8) {
            root = root.child(text(
                [left + col as f32 * pitch, top - m.line, m.row, m.line],
                col.to_string(),
                m.meta,
                self.colors.sub,
            ));
        }
        for i in 0..sim.layers {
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
                for (i, current) in active.iter().enumerate() {
                    let x = (i % sim.columns) as f32 * pitch;
                    let y = (i / sim.columns) as f32 * row + (row - cell_h) / 2.;
                    let bounds = Bounds::new(
                        point(b.left() + px(x), b.top() + px(y)),
                        size(px(pitch - gap), px(cell_h)),
                    );
                    win.paint_quad(
                        gpui::fill(
                            bounds,
                            rgb(blend(previous[i].ink(colors), current.ink(colors), mix)),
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
        .h(px(row * sim.layers as f32));
        root = root.child(grid);
        let legend = [
            ("In memory", Route::Hit),
            ("Read ahead", Route::Ahead),
            ("Late", Route::Late),
            ("Recent", Route::Trail),
        ];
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
        root
    }
}

/// Verify sample pacing and the activation budget for each layer.
#[cfg(test)]
mod tests {
    use super::*;
    /// Step counters stop on pause and do not catch up for time spent in the background.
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
        let sample = &data().experts;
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
