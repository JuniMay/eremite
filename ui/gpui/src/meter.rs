//! Rotary controls, monochrome charts and a progress display.
use super::*;
use crate::design::{Design, Param::*};
use crate::metrics::meter as gauge;
use crate::surface::{Finish, Paint};
use gpui::{PathBuilder, canvas, point};

/// Paint cumulative, rounded fills back to front. Each colored end overlaps
/// the next layer, keeping the measured boundary on the track's centerline.
pub fn paint_distribution(
    win: &mut Window,
    bounds: gpui::Bounds<gpui::Pixels>,
    parts: &[(f32, u32)],
    empty: u32,
) {
    distribution_layers(bounds, parts, empty, |rect, ink| {
        let radius = rect.size.height / 2.;
        win.paint_quad(gpui::fill(rect, rgb(ink)).corner_radii(radius));
    })
}

/// Each prefix lies inside the next one, including when it is shorter than
/// the track is tall. A very short fill starts as a dot at the left tip.
fn distribution_layers(
    bounds: gpui::Bounds<gpui::Pixels>,
    parts: &[(f32, u32)],
    empty: u32,
    mut paint: impl FnMut(gpui::Bounds<gpui::Pixels>, u32),
) {
    let width = bounds.size.width;
    let height = bounds.size.height;
    if width <= px(0.) || height <= px(0.) {
        return;
    }
    let mut fill = |end: f32, ink| {
        let w = width * end.min(1.);
        let h = height.min(w);
        if w > px(0.) {
            paint(
                gpui::Bounds::new(
                    point(bounds.left(), bounds.center().y - h / 2.),
                    gpui::size(w, h),
                ),
                ink,
            );
        }
    };
    let visible = parts
        .iter()
        .copied()
        .filter(|(f, _)| f.is_finite() && *f > 0.);
    let mut end = visible.clone().map(|(fraction, _)| fraction).sum::<f32>();
    if end < 1. {
        fill(1., empty);
    }
    for (fraction, ink) in visible.rev() {
        fill(end, ink);
        end -= fraction;
    }
}

/// Geometry of a distribution is independent of its palette or host page.
#[cfg(test)]
mod distribution_tests {
    use super::*;

    /// Keep endpoints exact at partial fills, overfull data and tiny positive shares.
    #[test]
    fn geometry_progress_endpoints_and_caps() {
        let bounds = gpui::Bounds::new(point(px(8.), px(3.)), gpui::size(px(200.), px(16.)));
        let layers = |parts: &[(f32, u32)]| {
            let mut result = Vec::new();
            distribution_layers(bounds, parts, 0, |rect, color| {
                assert_eq!(rect.left(), bounds.left());
                assert_eq!(rect.center().y, bounds.center().y);
                assert!(rect.size.height <= rect.size.width);
                assert!(rect.top() >= bounds.top() && rect.bottom() <= bounds.bottom());
                result.push((rect.size.width.as_f32(), rect.size.height.as_f32(), color))
            });
            result
        };
        assert_eq!(layers(&[]), [(200., 16., 0)]);
        assert_eq!(layers(&[(0., 1), (1., 2)]), [(200., 16., 2)]);
        assert_eq!(
            layers(&[(0.25, 1), (0.5, 2)]),
            [(200., 16., 0), (150., 16., 2), (50., 16., 1)]
        );
        assert_eq!(
            layers(&[(0.5, 1), (0.75, 2)]),
            [(200., 16., 2), (100., 16., 1)]
        );
        assert_eq!(layers(&[(0.01, 1)]), [(200., 16., 0), (2., 2., 1)]);
        assert_eq!(layers(&[(f32::NAN, 1), (-1., 2)]), [(200., 16., 0)]);
    }
}

/// Draw line segments in a shared coordinate system without native image assets.
fn strokes(segments: Vec<[f32; 4]>, weight: f32, ink: u32) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, _, w, _| {
            let mut path = PathBuilder::stroke(px(weight));
            let at = |x, y| point(bounds.left() + px(x), bounds.top() + px(y));
            for [a, b, c, d] in &segments {
                path.move_to(at(*a, *b));
                path.line_to(at(*c, *d));
            }
            if let Ok(p) = path.build() {
                w.paint_path(p, rgb(ink))
            }
        },
    )
    .absolute()
    .inset_0()
}
/// Convert a clockwise angle measured from the top into a point.
fn polar(x: f32, y: f32, r: f32, a: f32) -> [f32; 2] {
    [x + r * a.sin(), y - r * a.cos()]
}
/// Endpoints of a radial tick.
fn tick(x: f32, y: f32, r: f32, s: f32, a: f32) -> [f32; 4] {
    let [a1, b1] = polar(x, y, r, a);
    let [c, e] = polar(x, y, s, a);
    [a1, b1, c, e]
}
/// GPUI's y-axis points downward, so a positive cross product is clockwise.
/// Use relative angles to let the user grab anywhere without snapping the value.
pub struct DialDrag {
    /// Value to restore on cancellation.
    pub initial: f32,
    /// Progress around the usable arc.
    fraction: f32,
    /// Most recent noncentral pointer vector.
    last: Option<[f32; 2]>,
    /// Center of the dial in view coordinates.
    center: [f32; 2],
    /// Sweep in radians at the start of the gesture.
    sweep: f32,
    /// Radius within which the pointer angle is undefined.
    pivot: f32,
}
impl DialDrag {
    /// Capture a turn that begins inside the rim and outside the pivot.
    pub fn begin(
        design: Design,
        center: [f32; 2],
        point: [f32; 2],
        radius: f32,
        pivot: f32,
        initial: f32,
        spec: &crate::design::Spec,
    ) -> Option<Self> {
        let v = [point[0] - center[0], point[1] - center[1]];
        let r = v[0].hypot(v[1]);
        if r > radius || r <= pivot {
            return None;
        }
        Some(Self {
            initial,
            sweep: design.instruments().dial.sweep.to_radians(),
            fraction: (initial - spec.min) / (spec.max - spec.min),
            last: Some(v),
            center,
            pivot,
        })
    }
    /// Apply the angular change since the previous pointer event.
    pub fn turn(&mut self, point: [f32; 2], spec: &crate::design::Spec) -> f32 {
        let v = [point[0] - self.center[0], point[1] - self.center[1]];
        // The pivot has no stable angle. Re-anchor on the next usable sample,
        // including when a fast straight pass skips the center entirely.
        if v[0].hypot(v[1]) <= self.pivot {
            self.last = None;
        } else if let Some(p) = self.last.replace(v) {
            let cross = p[0] * v[1] - p[1] * v[0];
            let dot = p[0] * v[0] + p[1] * v[1];
            let chord = (p[0] - v[0]).hypot(p[1] - v[1]);
            if dot >= 0. || cross.abs() > self.pivot * chord {
                // Keep sub-step motion. Clamping here makes reversal immediate
                // after either end stop, even when the pointer crosses south.
                self.fraction = (self.fraction + cross.atan2(dot) / self.sweep).clamp(0., 1.);
            }
        }
        spec.quantize(spec.min + self.fraction * (spec.max - spec.min))
    }
}
/// The pointer and the scale use precisely the same angular interval.
pub fn knob(
    paint: &Paint,
    d: Design,
    [x, y]: [f32; 2],
    r: f32,
    value: f32,
    fx: (f32, f32),
) -> gpui::Div {
    let cfg = &d.instruments().dial;
    let span = cfg.sweep.to_radians();
    let fraction = value.clamp(0., 1.);
    let mut root = place(x - r, y - r, 2. * r, 2. * r);
    let mut lit = vec![];
    let mut off = vec![];
    for i in 0..=cfg.intervals {
        let f = i as f32 / cfg.intervals as f32;
        let angle = (f - 0.5) * span;
        let depth = if i % cfg.major_every == 0 {
            d.pad() + d.inset()
        } else {
            d.inset()
        };
        let line = tick(r, r, r - depth, r, angle);
        if f <= fraction {
            lit.push(line)
        } else {
            off.push(line)
        }
    }
    let radius = r - (d.pad() + d.inset()) * 2.;
    let left = r - radius;
    let rim = d.inset();
    let dia = 2. * (radius - rim);
    let a = (fraction - 0.5) * span;
    let width = (d[Stroke] / surface::SCALE).max(1.);
    root = root
        .child(strokes(lit, width * gauge::ACTIVE_WEIGHT, d.ink()))
        .child(strokes(off, width, d.muted()))
        .child(paint.layer(
            [left, left, 2. * radius, 2. * radius],
            radius,
            Finish::TabTrack,
        ))
        .child(paint.face(
            [left + rim, left + rim, dia, dia],
            dia / 2.,
            Finish::Dial,
            1.,
            fx,
        ))
        .child(strokes(
            vec![tick(
                r,
                r,
                radius - rim - d.pad() * 2.,
                radius - rim - d.inset(),
                a,
            )],
            width * gauge::NEEDLE_WEIGHT,
            d.control_ink(),
        ));
    root
}
/// The same local values drive the displays while progress advances.
pub fn display(
    paint: &Paint,
    d: Design,
    rect: [f32; 4],
    kind: usize,
    values: &[usize],
    phase: f32,
    hot: f32,
) -> gpui::Div {
    let [_, _, width, height] = rect;
    let cfg = &d.instruments().meter;
    let rim = surface::frame_gap(height, d);
    let pad = rim * 2.;
    let w = width - 2. * pad;
    let h = height - 2. * pad;
    let radius = d.list_radius().min(height * metrics::MAX_GUTTER);
    let mut unit = paint
        .layer(rect, radius + rim, Finish::Frame)
        .child(paint.layer(
            [rim, rim, width - 2. * rim, height - 2. * rim],
            radius,
            Finish::Screen,
        ));
    let mut face = place(pad, pad, w, h);
    let pen = d.ink();
    let grid = surface::blend(
        surface::renderer::packed(surface::renderer::theme(d).border_strong),
        d.accent(),
        hot,
    );
    let thickness = (d[Stroke] / surface::SCALE).max(0.5);
    let peak = values.iter().copied().max().unwrap_or(1).max(1) as f32;
    let value = |i: usize| {
        values
            .get(i % values.len().max(1))
            .copied()
            .unwrap_or_default() as f32
            / peak
    };
    match kind {
        0 => {
            let pitch = w / cfg.columns as f32;
            let step = h / cfg.steps as f32;
            let mut bars = vec![];
            let mut peaks = vec![];
            for i in 0..cfg.columns {
                let level =
                    (value(i * 4) * (1. - gauge::PULSE + phase * gauge::PULSE) * cfg.steps as f32)
                        .round() as usize;
                for j in 0..cfg.steps {
                    let y = h - (j as f32 + 0.5) * step;
                    let seg = [
                        pitch * (i as f32 + gauge::SIDE),
                        y,
                        pitch * (i as f32 + (1. - gauge::SIDE)),
                        y,
                    ];
                    if j < level {
                        bars.push(seg)
                    } else {
                        peaks.push(seg)
                    }
                }
            }
            face = face
                .child(strokes(peaks, step * gauge::BAND, grid))
                .child(strokes(bars, step * gauge::BAND, pen));
        }
        1 => {
            let mut scale = vec![];
            for i in 1..cfg.grid {
                let y = i as f32 * h / cfg.grid as f32;
                scale.push([0., y, w, y]);
            }
            for i in 1..2 * cfg.grid {
                let x = i as f32 * w / (cfg.grid * 2) as f32;
                scale.push([x, 0., x, h]);
            }
            let mut trace = vec![];
            for i in 1..values.len() {
                let dx = w / (values.len() - 1) as f32;
                let sample = |n| h * (1. - value(n) * (1. - gauge::PULSE + phase * gauge::PULSE));
                trace.push([(i - 1) as f32 * dx, sample(i - 1), i as f32 * dx, sample(i)]);
            }
            face = face.child(strokes(scale, thickness, grid)).child(strokes(
                trace,
                thickness * gauge::NEEDLE_WEIGHT,
                pen,
            ));
        }
        2 => {
            let dx = w / cfg.columns as f32;
            let dy = h / cfg.rows as f32;
            let side = dx.min(dy) * gauge::DOT_FILL;
            for j in 0..cfg.rows {
                for i in 0..cfg.columns {
                    let level = value(i + cfg.columns * j);
                    let tint = surface::blend(
                        grid,
                        pen,
                        (level * level + phase * level * gauge::DOT_PULSE).min(1.),
                    );
                    face = face.child(
                        place(
                            (i as f32 + 0.5) * dx - side / 2.,
                            (j as f32 + 0.5) * dy - side / 2.,
                            side,
                            side,
                        )
                        .rounded_full()
                        .bg(rgb(tint)),
                    );
                }
            }
        }
        _ => {
            let r = (w / 2.).min(h);
            let sweep = std::f32::consts::PI * gauge::ARC;
            let mut ticks = Vec::new();
            for i in 0..=cfg.ticks {
                let f = i as f32 / cfg.ticks as f32;
                let frac = if i % d.instruments().dial.major_every == 0 {
                    gauge::TICKS[0]
                } else {
                    gauge::TICKS[1]
                };
                ticks.push(tick(w / 2., h, r * frac, r, (f - 0.5) * sweep))
            }
            let a = (phase - 0.5) * sweep;
            face = face
                .child(strokes(ticks, thickness * 2., pen))
                .child(strokes(
                    vec![tick(w / 2., h, 0., r * gauge::NEEDLE, a)],
                    thickness * gauge::NEEDLE_WEIGHT,
                    d.accent(),
                ))
                .child(
                    place(w / 2. - rim, h - rim, 2. * rim, 2. * rim)
                        .rounded_full()
                        .bg(rgb(pen)),
                );
        }
    }
    unit = unit.child(face);
    unit
}
/// Segmented progress display and a fixed-width counter in one bezel.
pub fn progress(
    paint: &Paint,
    d: Design,
    r: [f32; 4],
    progress: f32,
    mono: gpui::SharedString,
) -> gpui::Div {
    let [_, _, w, h] = r;
    let p = surface::frame_gap(h, d);
    let radius = d.radius(h);
    let mut unit = paint.layer(r, radius, Finish::Frame).child(paint.layer(
        [p, p, w - 2. * p, h - 2. * p],
        (radius - p).max(0.),
        Finish::Screen,
    ));
    let label = d[Mono] * gauge::PERCENT_EMS;
    let length = w - label - (gauge::START + metrics::GROUP_INSET) * p;
    let count = d.instruments().meter.ticks;
    let dim = surface::renderer::packed(surface::renderer::theme(d).border_strong);
    let (lit, label_ink) = (d.accent(), d.ink());
    let dx = length / count as f32;
    for i in 0..count {
        let k = (progress * count as f32 - i as f32).clamp(0., 1.);
        let shade = surface::blend(dim, lit, k);
        unit = unit.child(
            place(
                gauge::START * p + dx * i as f32,
                h / 2. - p,
                dx * gauge::LIGHT_WIDTH,
                2. * p,
            )
            .rounded(px(dx * gauge::LIGHT_RADIUS))
            .bg(rgb(shade)),
        );
    }
    unit.child(
        place(w - label - 2. * p, 0., label, h)
            .flex()
            .items_center()
            .justify_center()
            .font_family(mono)
            .text_size(px(d[Mono]))
            .font_weight(FontWeight::MEDIUM)
            .text_color(rgb(label_ink))
            .child(format!("{:02.0}%", progress * 100.)),
    )
}

/// Checks for dial tests.
#[cfg(test)]
mod dial_tests {
    use super::*;
    /// Starting outside the dial or on the pivot cannot move the pointer.
    #[test]
    fn dial_ignores_unstable_center_and_square_corners() {
        let d = Design::default();
        let (min, max) = Bevel.bounds();
        let s = &crate::design::Spec { min, max, step: 1. };
        let start = |p| DialDrag::begin(d, [0., 0.], p, 100., 8., 50., s);
        assert!(start([90., 90.]).is_none());
        assert!(start([1., 0.]).is_none());
        let mut turn = start([60., 0.]).unwrap();
        for p in [[0., 0.], [-60., 0.], [60., 0.], [33., 0.]] {
            assert_eq!(turn.turn(p, s), 50.);
        }
    }
    /// Small samples must accumulate without rounding each delta to zero.
    #[test]
    fn fine_and_coarse_turns_end_at_the_same_tick() {
        let d = Design::default();
        let (min, max) = Bevel.bounds();
        let s = &crate::design::Spec { min, max, step: 1. };
        let turn = |steps: usize| {
            let mut dial = DialDrag::begin(d, [0., 0.], [0., -50.], 100., 8., 40., s).unwrap();
            let mut value = 40.;
            for i in 1..=steps {
                value = dial.turn(
                    polar(
                        0.,
                        0.,
                        50.,
                        d.instruments().dial.sweep.to_radians() * 0.25 * i as f32 / steps as f32,
                    ),
                    s,
                );
            }
            value
        };
        assert_eq!(turn(1), 65.);
        assert_eq!(turn(300), turn(1));
    }
}
