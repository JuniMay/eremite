//! Time-based damped springs. Only moving controls request animation frames.
use std::time::Instant;

use crate::design::Design;
/// Resolved timing and damping for control motion.
#[derive(Clone, Copy, Debug)]
pub struct Response {
    /// Whether animations resolve immediately.
    pub reduced: bool,
    /// Natural angular frequency of the spring.
    pub rate: f32,
    /// Damping ratio relative to critical damping.
    pub damping: f32,
    /// Time in seconds for a drag to settle.
    pub follow: f32,
    /// Delay in seconds before lifting a held control.
    pub hold: f32,
    /// Minimum duration of tap feedback.
    pub tap: f32,
    /// Press transition duration in seconds.
    pub duration: f32,
    /// Minimum pointer travel in logical points.
    pub threshold: f32,
}
impl Default for Response {
    /// Initial state.
    fn default() -> Self {
        Design::default().motion()
    }
}
impl Response {
    /// Advance by an elapsed interval in seconds.
    pub fn apply(self, s: &mut Spring, dt: f32) {
        if self.reduced {
            *s = Spring::at(s.goal)
        } else {
            s.step(dt, self.rate, self.damping)
        }
    }
}
/// The short press lift on draggable handles.
#[derive(Default, Clone, Copy)]
pub struct Lift {
    /// Displayed value.
    pub value: f32,
    /// Current destination.
    pub goal: f32,
    /// Linear progress before easing.
    t: f32,
}
impl Lift {
    /// Advance motion by the elapsed seconds.
    pub fn step(&mut self, dt: f32, duration: f32) {
        if duration == 0. {
            self.t = self.goal;
        } else {
            self.t += (self.goal - self.t).clamp(-dt / duration, dt / duration)
        }
        // Evaluate from the closer endpoint to avoid rounding back down
        // by a fraction of a pixel near the end of an opening.
        let u = self.t.min(1. - self.t);
        let eased = u.powi(3) * (10. + u * (6. * u - 15.));
        self.value = if self.t <= 0.5 { eased } else { 1. - eased };
    }
    /// Whether another animation frame is needed.
    pub fn moving(&self) -> bool {
        self.t != self.goal
    }
}
/// Displacement and velocity of a single damped oscillator.
#[derive(Default, Clone, Copy)]
pub struct Spring {
    /// Displayed value.
    pub value: f32,
    /// Distance lost when adding a small step to a large display coordinate.
    remainder: f32,
    /// Current speed in value units per second.
    velocity: f32,
    /// Current destination.
    pub goal: f32,
}
impl Spring {
    /// Create a stationary spring at the supplied value.
    pub fn at(value: f32) -> Self {
        Self {
            value,
            goal: value,
            velocity: 0.,
            remainder: 0.,
        }
    }
    /// Whether another animation frame is needed.
    pub fn moving(&self) -> bool {
        self.value != self.goal || self.velocity != 0.
    }
    /// A popup follows the same critically damped motion as its highlight.
    pub fn reveal(&mut self, visible: bool, d: Design, dt: f32) -> bool {
        self.follow_menu(f32::from(visible), d, dt)
    }

    /// On a new target, the time since the last frame belongs to the old
    /// target. Start at the displayed position and let the next frame move it.
    pub fn follow_menu(&mut self, target: f32, d: Design, dt: f32) -> bool {
        if d.reduced {
            *self = Self::at(target);
        } else if self.goal != target {
            self.goal = target;
            self.velocity = 0.;
        } else if self.moving() {
            self.step(dt, d.settling_rate(), 1.);
        }
        self.moving()
    }
    /// Advance motion by the elapsed seconds.
    pub fn step(&mut self, dt: f32, rate: f32, damping: f32) {
        if dt <= 0. || !self.moving() {
            return;
        }
        // Closed form for x'' + 2*zeta*w*x' + w^2*(x-goal) = 0.
        let decay = rate * damping;
        let wave = rate * (1. - damping * damping).sqrt();
        let (s, c) = (wave * dt).sin_cos();
        let k = (-decay * dt).exp();
        let x = (self.value - self.goal) + self.remainder;
        let v = self.velocity;
        let sin_over_wave = if wave == 0. { dt } else { s / wave };
        let distance = k * (x * c + (v + decay * x) * sin_over_wave);
        self.value = self.goal + distance;
        // Carry subpixel steps forward until they can change the displayed value.
        self.remainder = distance - (self.value - self.goal);
        self.velocity = k * (v * c - (v * decay + x * rate * rate) * sin_over_wave);
        if (self.value - self.goal).abs() < crate::metrics::REST[0]
            && self.velocity.abs() < crate::metrics::REST[1]
        {
            *self = Self::at(self.goal);
        }
    }
}
/// Checks for spring tests.
#[cfg(test)]
mod spring_tests {
    use super::*;
    /// A long scroll must finish even when individual steps fall below the coordinate precision.
    #[test]
    fn long_motion_returns_to_idle() {
        let mut spring = Spring::at(0.);
        spring.goal = 9984.;
        for _ in 0..240 {
            spring.step(1. / 120., 18., 1.);
        }
        assert_eq!(spring.value, spring.goal);
        assert!(!spring.moving());
    }
    /// Retargeting never jumps, even after a long idle frame. Reduced motion snaps.
    #[test]
    fn reveal_reverses_mid_flight_and_respects_reduced_motion() {
        let mut d = Design::default();
        let dt = d[crate::design::Param::Settle] / 1000. / 8.;
        let mut fade = Spring::default();
        for _ in 0..4 {
            assert!(fade.reveal(true, d, dt));
        }
        let mid = fade.value;
        assert!(mid > 0. && mid < 1.);
        assert!(fade.reveal(false, d, 1.));
        assert_eq!(fade.value, mid);
        assert!(fade.reveal(false, d, dt));
        let reversed = fade.value;
        assert!(reversed < mid);
        assert!(fade.reveal(true, d, dt));
        assert_eq!(fade.value, reversed);
        assert!(fade.reveal(true, d, dt));
        assert!(fade.value > reversed);
        d.reduced = true;
        assert!(!fade.reveal(false, d, dt));
        assert_eq!(fade.value, 0.);
        assert!(!fade.reveal(true, d, dt));
        assert_eq!(fade.value, 1.);
    }
    /// Elapsed time is independent of frame rate.
    #[test]
    fn elapsed_time_is_independent_of_frame_rate() {
        let sample = |hz: usize| {
            let mut s = Spring::at(0.);
            s.goal = 1.;
            for _ in 0..hz / 10 {
                Response::default().apply(&mut s, 1. / hz as f32);
            }
            s.value
        };
        assert!((sample(60) - sample(120)).abs() < 0.001);
    }
}

use gpui::{Context, Div, ElementId, MouseButton, Stateful, prelude::*};
use std::collections::HashMap;

/// A hover, a press and a selected state share the same time base across windows.
#[derive(Default)]
struct Signal {
    /// Whether the pointer targets this control.
    hot: Spring,
    /// Amount of press feedback.
    pressure: Spring,
    /// Whether the pointer button remains down.
    held: bool,
    /// Time left for short tap feedback.
    remaining: f32,
    /// Whether the signal has a new target.
    changed: bool,
}
/// Animated feedback keeps the original hit area stationary.
#[derive(Default, Clone, Copy, PartialEq)]
pub struct Feel {
    /// Current hover strength.
    pub hover: f32,
    /// Amount of press feedback.
    pub pressure: f32,
}
impl From<(f32, f32)> for Feel {
    /// Convert hover and pressure to one feedback state.
    fn from(v: (f32, f32)) -> Self {
        Self {
            hover: v.0,
            pressure: v.1,
        }
    }
}
/// Animation state keyed by stable control identifiers.
pub struct Cues {
    /// Active and fading controls.
    signals: HashMap<ElementId, Signal>,
    /// Clock reading used for the last update.
    last: Instant,
    /// Current motion settings.
    policy: Response,
}
impl Default for Cues {
    /// Initial state.
    fn default() -> Self {
        Self {
            signals: HashMap::new(),
            last: Instant::now(),
            policy: Response::default(),
        }
    }
}
impl Cues {
    /// Animate a brief keyboard or click activation.
    pub fn tap(&mut self, key: &ElementId) {
        self.set(key, None, Some(true));
        self.set(key, None, Some(false));
    }
    /// Whether the pointer targets this control.
    pub fn hot(&self, key: impl Into<ElementId>) -> bool {
        self.signals
            .get(&key.into())
            .is_some_and(|a| a.hot.goal > 0.)
    }
    /// Read hover and pressure for an element.
    pub fn values(&self, key: impl Into<ElementId>) -> (f32, f32) {
        self.signals.get(&key.into()).map_or((0., 0.), |s| {
            (s.hot.value.clamp(0., 1.), s.pressure.value.clamp(0., 1.))
        })
    }
    /// Read the interpolated feedback for a control.
    pub fn feel(&self, key: impl Into<ElementId>) -> Feel {
        self.signals
            .get(&key.into())
            .map_or(Feel::default(), |s| Feel {
                hover: s.hot.value.clamp(0., 1.),
                pressure: s.pressure.value.clamp(0., 1.),
            })
    }
    /// Change pending hover or press targets.
    fn set(&mut self, key: &ElementId, hot: Option<bool>, held: Option<bool>) -> bool {
        let a = self.signals.entry(key.clone()).or_default();
        if let Some(on) = hot {
            let v = if on { 1. } else { 0. };
            if a.hot.goal == v {
                return false;
            }
            a.hot.goal = v;
        }
        if let Some(on) = held {
            if on == a.held {
                return false;
            }
            a.held = on;
            if on && !self.policy.reduced {
                a.remaining = self.policy.tap
            }
        }
        a.changed = true;
        true
    }
    /// Release captured feedback on focus loss.
    pub fn clear(&mut self) {
        self.signals.clear()
    }
    /// Advance feedback and discard idle entries.
    pub fn advance(&mut self, d: Design, now: Instant) -> bool {
        self.policy = d.motion();
        let dt = now.saturating_duration_since(self.last).as_secs_f32();
        self.last = now;
        let mut active = false;
        self.signals.retain(|_, a| {
            let pending = !d.reduced && a.remaining > 0.;
            if !a.changed {
                a.remaining = (a.remaining - dt).max(0.)
            }
            a.pressure.goal = if a.held || pending { 1. } else { 0. };
            let delta = if a.changed { 0. } else { dt };
            a.changed = false;
            self.policy.apply(&mut a.hot, delta);
            self.policy.apply(&mut a.pressure, delta);
            let run = a.hot.moving() || a.pressure.moving() || pending;
            active |= run;
            run || a.held || a.hot.goal > 0.
        });
        active
    }
}

/// Native GPUI events set targets. Rendering interpolates both press and release.
pub fn feedback<T: 'static>(
    v: Stateful<Div>,
    id: impl Into<ElementId>,
    get: fn(&mut T) -> &mut Cues,
    cx: &Context<T>,
) -> Stateful<Div> {
    let key = id.into();
    let a = key.clone();
    let b = key.clone();
    let c = key.clone();
    v.on_hover(cx.listener(move |g, on: &bool, _, cx| {
        if get(g).set(&a, Some(*on), None) {
            cx.notify()
        }
    }))
    .on_mouse_down(
        MouseButton::Left,
        cx.listener(move |g, _: &gpui::MouseDownEvent, _, cx| {
            get(g).set(&b, None, Some(true));
            cx.notify()
        }),
    )
    // Click handlers can stop bubbling before a normal mouse-up listener runs.
    .capture_any_mouse_up(cx.listener(move |g, e: &gpui::MouseUpEvent, _, cx| {
        if e.button == MouseButton::Left && get(g).set(&c, None, Some(false)) {
            cx.notify()
        }
    }))
    .on_mouse_up_out(
        MouseButton::Left,
        cx.listener(move |g, _, _, cx| {
            if get(g).set(&key, None, Some(false)) {
                cx.notify()
            }
        }),
    )
}

/// Checks for feedback tests.
#[cfg(test)]
mod feedback_tests {
    use super::*;
    /// Reversible hover and immediate accessible feedback.
    #[test]
    fn reversible_hover_and_immediate_accessible_feedback() {
        let d = Design::default();
        let t = Instant::now();
        let mut c = Cues::default();
        let key = gpui::ElementId::from("face");
        c.set(&key, Some(true), None);
        assert!(c.advance(d, t));
        c.advance(d, t + std::time::Duration::from_millis(35));
        let mid = c.values(key.clone()).0;
        assert!((0.01..0.99).contains(&mid), "{mid}");
        c.set(&key, Some(false), None);
        c.advance(d, t + std::time::Duration::from_millis(36));
        assert_eq!(mid, c.values(key.clone()).0);
        assert!(!c.advance(d, t + std::time::Duration::from_secs(1)));
        let mut immediate = d;
        immediate.reduced = true;
        c.set(&key, Some(true), Some(true));
        assert!(!c.advance(immediate, t + std::time::Duration::from_secs(2)));
        assert_eq!(c.values(key), (1., 1.));
    }
}

/// Checks for press tests.
#[cfg(test)]
mod press_tests {
    use super::*;
    /// A tap between frames survives a late frame.
    #[test]
    fn a_tap_between_frames_survives_a_late_frame() {
        let mut fx = Cues::default();
        let d = Design::default();
        let key = gpui::ElementId::from("confirm");
        fx.set(&key, None, Some(true));
        fx.set(&key, None, Some(false));
        let now = Instant::now() + std::time::Duration::from_millis(95);
        for i in 0..6 {
            fx.advance(d, now + std::time::Duration::from_millis(16 * i));
            if fx.values(key.clone()).1 > 0.25 {
                return;
            }
        }
        panic!("click ended before it produced visible feedback");
    }
}

/// Visibility must follow the same elapsed-time spring as a menu selection.
#[cfg(test)]
mod popup_response {
    use super::*;

    /// The popup and highlight move together.
    #[test]
    fn the_popup_and_highlight_move_together() {
        let d = Design::default();
        let mut panel = Spring::default();
        let mut row = Spring::default();
        for open in [true, false, true] {
            for dt in [0., 1. / 120., 1. / 60., 1. / 30.] {
                panel.reveal(open, d, dt);
                row.follow_menu(f32::from(open), d, dt);
                assert!(
                    (row.value - panel.value).abs() < f32::EPSILON,
                    "highlight {}, popup {}",
                    row.value,
                    panel.value
                );
            }
        }
    }
}
