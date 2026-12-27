//! Portable, pointer-driven control handles. All distances are in logical points.
use super::*;
use crate::design::{Design, Param::*};
use gpui::{SharedString, TextAlign, TextRun, canvas, point};
use motion::{Lift, Spring};

/// Behavior of a draggable handle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Discrete choices with optional bounce.
    Tab,
    /// Two positions with tap-to-toggle behavior.
    Switch,
    /// A continuous track with discrete value steps.
    Slider,
}

/// Position is in local track units: tab index, switch fraction, or slider step.
pub struct Track {
    /// Mapping between drag position and value.
    pub kind: Kind,
    /// Committed position in track units.
    pub selected: f32,
    /// Last valid position.
    pub end: f32,
    /// Center of the first choice in points.
    pub start: f32,
    /// Distance between consecutive values.
    pub step: f32,
    /// Actual face height after fitting the selected tab to a strip.
    pub(crate) tab_height: Option<f32>,
    /// Animated position of the handle.
    pub position: Spring,
    /// Feedback for a press or hold.
    pub lift: Lift,
    /// Brief lift for a release that came before the hold threshold.
    tap_until: Option<Instant>,
    /// Dimensions and motion policy.
    pub design: Design,
    /// Location and time of the current press.
    pressed: Option<(f32, Instant)>,
    /// Whether the pointer crossed the drag threshold.
    moved: bool,
    /// Time used for the last animation update.
    last: Instant,
}
impl Track {
    /// Create a handle with a value, upper limit, origin and step.
    pub fn new(kind: Kind, value: f32, end: f32, start: f32, step: f32, now: Instant) -> Self {
        Self {
            kind,
            selected: value,
            end,
            start,
            step,
            tab_height: None,
            position: Spring::at(value),
            lift: Lift::default(),
            tap_until: None,
            design: Design::default(),
            pressed: None,
            moved: false,
            last: now,
        }
    }
    /// Current coordinate along the track.
    pub fn center(&self) -> f32 {
        self.start + self.step * self.position.value.clamp(0., self.end)
    }
    /// Synchronize a slider with a value edited outside the track.
    pub fn mirror_slider(&mut self, ratio: f32, pressed: bool, now: Instant) {
        self.update(now);
        self.selected = ratio;
        self.position = Spring::at(ratio);
        self.lift.goal = if pressed { 1. } else { 0. };
        if self.design.reduced {
            self.lift.step(0., 0.);
        }
    }
    /// Whether there is an active press.
    pub fn down(&self) -> bool {
        self.pressed.is_some()
    }
    /// Whether the track needs another frame.
    pub fn moving(&self) -> bool {
        self.lift.moving()
            || self.position.moving()
            || self.tap_until.is_some()
            || self.down() && self.lift.goal == 0.
    }
    /// Map a pointer coordinate to a value in range.
    fn target(&self, x: f32) -> f32 {
        // A collapsed strip has no inverse mapping from pixels to steps.
        if self.step == 0. {
            return self.selected;
        }
        ((x - self.start) / self.step).clamp(0., self.end)
    }
    /// Commit a choice and release the handle.
    pub fn choose(&mut self, n: f32) {
        if self.kind == Kind::Tab && !self.design.bounce {
            self.position = Spring::at(self.position.value);
        }
        self.selected = n.round().clamp(0., self.end);
        self.position.goal = self.selected;
        self.tap_until = None;
        self.lift.goal = 0.;
        self.pressed = None;
    }
    /// Start tracking a pointer press.
    pub fn begin(&mut self, x: f32, now: Instant) {
        self.update(now);
        self.tap_until = None;
        self.pressed = Some((x, now));
        self.moved = false;
        if self.kind != Kind::Switch {
            self.position.goal = self.target(x).round()
        }
        if self.kind == Kind::Slider {
            self.position = Spring::at(self.position.goal);
        }
    }
    /// Move a held control without committing its selection.
    pub fn drag(&mut self, x: f32, now: Instant) {
        let Some((down, _)) = self.pressed else {
            return;
        };
        self.update(now);
        self.moved |= (x - down).abs() > self.design.motion().threshold;
        if !self.moved {
            return;
        }
        self.lift.goal = 1.;
        let dest = self.target(x);
        if self.kind == Kind::Slider {
            self.position = Spring::at(dest.round());
        } else {
            self.position.goal = dest;
        }
    }
    /// Release and commit the indicated position.
    pub fn end(&mut self, x: f32, now: Instant) {
        if self.down() {
            self.drag(x, now);
            let result = if self.kind == Kind::Switch && !self.moved {
                1. - self.selected
            } else {
                self.target(x)
            };
            let tap = self.kind == Kind::Tab
                && !self.moved
                && !self.design.reduced
                && self.lift.value == 0.;
            self.choose(result);
            if tap {
                self.tap_until =
                    Some(now + std::time::Duration::from_secs_f32(self.design.motion().tap));
                self.lift.goal = 1.;
            }
        }
    }
    /// Return to the last committed value.
    pub fn cancel(&mut self) {
        self.choose(self.selected)
    }
    /// Integrate drag and selection motion up to the supplied time.
    pub fn update(&mut self, now: Instant) {
        let dt = now.saturating_duration_since(self.last).as_secs_f32();
        self.last = now;
        if self
            .tap_until
            .is_some_and(|deadline| now >= deadline || self.design.reduced)
        {
            self.tap_until = None;
            self.lift.goal = 0.;
        }
        let mut lift_dt = dt;
        if let Some((_, start)) = self.pressed
            && self.lift.goal == 0.
        {
            // Treat a held selection and a short click separately.
            let wait = if self.kind == Kind::Tab {
                self.design.motion().hold
            } else {
                0.
            };
            lift_dt = (now.saturating_duration_since(start).as_secs_f32() - wait).clamp(0., dt);
            if lift_dt > 0. {
                self.lift.goal = 1.;
            }
        }
        let m = self.design.motion();
        if self.design.reduced {
            if self.down() {
                self.lift.goal = 1.;
            }
            self.lift.step(0., 0.);
            self.position = Spring::at(self.position.goal);
            return;
        }
        self.lift.step(lift_dt, m.duration);
        if self.down() && self.moved {
            if m.follow == 0. {
                self.position = Spring::at(self.position.goal)
            } else {
                self.position
                    .step(dt, metrics::CRITICAL_RATE / m.follow, 1.)
            }
        } else {
            if self.kind == Kind::Tab && !self.design.bounce {
                self.position.step(dt, self.design.settling_rate(), 1.)
            } else {
                m.apply(&mut self.position, dt)
            }
        }
    }
    /// A press displaces the label inside a stationary, concentric outline.
    pub fn size(&self) -> (f32, f32) {
        let d = self.design;
        let c = d.content();
        match self.kind {
            Kind::Tab => (
                self.step,
                self.tab_height
                    .unwrap_or_else(|| d.outer() - 2. * d.tab_inset(d.outer())),
            ),
            Kind::Switch => (d.switch_thumb(), c),
            Kind::Slider => (c * d[ThumbW], c * d[ThumbH]),
        }
    }
}

/// Center text using the actual line metrics. Keep it clear of both bevels.
pub fn labels(names: &[String], track: &Track, cy: f32, hot: Vec<f32>) -> impl IntoElement {
    let names = names.to_vec();
    let (start, step, selected) = (track.start, track.step, track.position.value);
    let d = track.design;
    let travel = d.press_offset(d.row(), track.lift.value);
    canvas(
        |_, _, _| (),
        move |bounds, _, w, cx| {
            let style = w.text_style();
            for (i, label) in names.into_iter().enumerate() {
                let center = start + i as f32 * step;
                if center + step / 2. < 0. || center - step / 2. > bounds.size.width.as_f32() {
                    continue;
                }
                let active = (1. - (selected - i as f32).abs()).max(0.);
                let mut font = style.font();
                font.weight = d.selection_weight(active);
                let ink = surface::blend(
                    d.track_ink(),
                    d.control_ink(),
                    active + hot[i] * d.ratio(Hover),
                );
                let run = TextRun {
                    len: label.len(),
                    font,
                    color: rgb(ink).into(),
                    background_color: None,
                    underline: None,
                    strikethrough: None,
                };
                let text: SharedString = label.into();
                let shape = |sz: f32| {
                    w.text_system().shape_line(
                        text.clone(),
                        px(sz),
                        std::slice::from_ref(&run),
                        None,
                    )
                };
                let mut line = shape(d[Font]);
                let available = (step - 2. * d.inset()).max(1.);
                if line.width.as_f32() > available {
                    line = shape(d[Font] * available / line.width.as_f32())
                }
                let h = (line.ascent + line.descent).as_f32().ceil();
                let x = bounds.left() + px(center) - line.width * 0.5;
                let y = bounds.top() + px(cy - h * 0.5 + travel * active);
                let _ = line.paint(point(x, y), px(h), TextAlign::Left, None, w, cx);
            }
        },
    )
    .absolute()
    .size_full()
}
/// Regression checks.
#[cfg(test)]
mod tests {
    use super::*;
    /// Create a tab track at the supplied test time.
    fn at(n: u64, t: Instant) -> Instant {
        t + std::time::Duration::from_millis(n)
    }
    /// Disabling tab bounce settles without passing the target.
    #[test]
    fn disabling_tab_bounce_settles_without_passing_the_target() {
        let start = Instant::now();
        let mut tab = Track::new(Kind::Tab, 0., 7., 0., 54., start);
        tab.design.bounce = false;
        tab.choose(5.);
        for ms in 1..=800 {
            let last = tab.position.value;
            tab.update(at(ms, start));
            assert!((last..=5.).contains(&tab.position.value));
        }
        assert_eq!(tab.position.value, 5.);
        assert!(!tab.moving());
        assert!(!tab.design.reduced);
        assert!(tab.design[Overshoot] > 0.);
    }
    /// Release preserves the track inset after reversing direction.
    #[test]
    fn release_preserves_the_track_inset_after_reversing_direction() {
        let start = Instant::now();
        let mut t = Track::new(Kind::Tab, 0., 7., 42., 84., start);
        let rect = t.size();
        t.begin(42., start);
        for (i, x) in [278., 500., 224., 42.].into_iter().enumerate() {
            t.drag(x, at(120 + 45 * i as u64, start));
            assert_eq!(t.size(), rect);
        }
        t.end(42., at(320, start));
        t.update(at(1200, start));
        assert_eq!(t.selected, 0.);
        assert!(!t.moving());
    }
    /// Selection uses the whole inset segment.
    #[test]
    fn selection_uses_the_whole_inset_segment() {
        let tab = Track::new(Kind::Tab, 0., 7., 63.5, 79., Instant::now());
        let width = tab.size().0;
        assert_eq!(
            tab.center() - width / 2.,
            24.,
            "the first segment starts at the inner left edge"
        );
        assert_eq!(tab.start + tab.step * tab.end + width / 2., 656.);
    }
    /// Tab tracks before release and then settles.
    #[test]
    fn tab_tracks_before_release_and_then_settles() {
        let t = Instant::now();
        let mut tab = Track::new(Kind::Tab, 0., 7., 60., 80., t);
        tab.begin(60., t);
        tab.design[Duration] = 140.;
        tab.update(at(180, t));
        assert!(tab.down() && tab.lift.value > 0.9);
        tab.drag(360., at(200, t));
        tab.update(at(310, t));
        assert!((tab.center() - 360.).abs() < 1.);
        assert_eq!(tab.selected, 0.);
        tab.end(360., at(310, t));
        assert_eq!(tab.selected, 4.);
        tab.update(at(950, t));
        assert!(!tab.moving());
        assert_eq!(tab.center(), 380.);
    }
    /// Switch lifts and reverses without a second toggle.
    #[test]
    fn switch_lifts_and_reverses_without_a_second_toggle() {
        let t = Instant::now();
        let mut a = Track::new(Kind::Switch, 1., 1., 13., 14., t);
        let rest = a.size();
        a.begin(27., t);
        a.update(at(220, t));
        assert!(a.lift.value > 0.9);
        assert_eq!(rest, a.size());
        a.drag(11., at(260, t));
        a.drag(26., at(310, t));
        a.end(26., at(350, t));
        assert_eq!(a.selected, 1.);
        a.begin(27., at(460, t));
        a.end(27., at(485, t));
        assert_eq!(a.selected, 0.);
    }
    /// Held then cancelled tab stops scheduling frames.
    #[test]
    fn held_then_cancelled_tab_stops_scheduling_frames() {
        let t = Instant::now();
        let mut tab = Track::new(Kind::Tab, 3., 7., 60., 80., t);
        tab.begin(300., t);
        tab.drag(379., at(60, t));
        tab.update(at(800, t));
        assert!(tab.down() && !tab.moving());
        tab.cancel();
        tab.update(at(1550, t));
        assert!(!tab.down() && !tab.moving());
        assert_eq!(tab.center(), 300.);
    }
    /// Slider clamps and cancellation restores the starting step.
    #[test]
    fn slider_clamps_and_cancellation_restores_the_starting_step() {
        let t = Instant::now();
        let mut a = Track::new(Kind::Slider, 10., 40., 10., 6., t);
        a.begin(140., t);
        a.drag(-5., at(30, t));
        assert_eq!(a.position.value, 0.);
        a.drag(330., at(50, t));
        assert_eq!(a.position.value, 40.);
        a.cancel();
        a.update(at(800, t));
        assert_eq!(a.position.value, 10.);
        assert!(!a.moving());
    }
}
