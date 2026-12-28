//! Per-view motion for tab panels, selection indicators and disclosures.
use crate::{
    Design, Paint, Rect,
    motion::Spring,
    place,
    track::{Kind, Track},
    widgets::Strip,
};
use gpui::{Div, ElementId, Window, prelude::*};
use std::{
    any::Any,
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
    time::Instant,
};

/// Choose the axis along which later panels enter the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Later panels enter from the right.
    Horizontal,
    /// Later panels enter from below.
    Vertical,
}

/// Live panels share a continuous position measured in viewport lengths.
struct Slide {
    /// Selected item in the caller's order.
    target: usize,
    /// Keys and consecutive physical positions, independent of skipped tab indices.
    slots: Vec<(usize, f32)>,
    /// Position of the viewport along the strip.
    position: Spring,
}
impl Slide {
    /// The initial selection is fully visible.
    fn at(target: usize) -> Self {
        Self {
            target,
            slots: vec![(target, 0.)],
            position: Spring::default(),
        }
    }

    /// Preserve every visible origin on interruption. A reversal reuses the old slot.
    fn advance(&mut self, target: usize, d: Design, dt: f32) {
        if d.reduced {
            self.settle(target);
            return;
        }
        if target != self.target {
            let here = self.position.value;
            self.slots.retain(|(_, slot)| (*slot - here).abs() < 1.);
            let destination =
                if let Some((_, slot)) = self.slots.iter().find(|(key, _)| *key == target) {
                    *slot
                } else {
                    // Only the two neighboring panels can intersect a viewport.
                    let slot = if target > self.target {
                        here.ceil() + 1.
                    } else {
                        here.floor() - 1.
                    };
                    self.slots.push((target, slot));
                    slot
                };
            self.target = target;
            self.position = Spring::at(here);
            self.position.goal = destination;
        } else if self.position.moving() {
            self.position.step(dt, d.settling_rate(), 1.);
        }
        if !self.position.moving() && self.slots.len() > 1 {
            self.settle(target)
        }
    }
    /// Release outgoing slots and avoid accumulated position drift.
    fn settle(&mut self, key: usize) {
        self.slots.clear();
        self.slots.push((key, 0.));
        self.target = key;
        self.position = Spring::default();
    }
    /// Build the destination first so its paint cache remains stable on completion.
    fn frame(&self, id: ElementId, axis: Axis) -> Panels {
        let mut visible = Vec::with_capacity(self.slots.len());
        for &(key, slot) in &self.slots {
            let offset = slot - self.position.value;
            if key == self.target || offset.abs() < 1. {
                visible.push((key, offset))
            }
        }
        visible.sort_by_key(|(key, _)| *key != self.target);
        Panels {
            id,
            axis,
            visible,
            gap: 0.,
        }
    }
}

/// A clipped view of a transition, independent of the caller's application state.
pub struct Panels {
    /// Scope the child keys to this particular viewport.
    id: ElementId,
    /// Separation between adjacent panels in logical points.
    gap: f32,
    /// Direction of travel.
    axis: Axis,
    /// Requested and outgoing panels with their normalized offsets.
    visible: Vec<(usize, f32)>,
}
impl Panels {
    /// Override the design spacing between successive panels without changing the settled bounds.
    pub fn with_gap(mut self, points: f32) -> Self {
        self.gap = points.max(0.);
        self
    }
    /// Lay out the selected content and its outgoing neighbors within the supplied bounds.
    /// Keep the controls that change the selection outside these bounds.
    pub fn paint(self, [x, y, w, h]: Rect, mut content: impl FnMut(usize) -> Div) -> Div {
        let mut viewport = gpui::div()
            .id(self.id)
            .absolute()
            .inset_0()
            .overflow_hidden();
        let length = self.gap
            + match self.axis {
                Axis::Horizontal => w,
                Axis::Vertical => h,
            };
        for (slot, (key, offset)) in self.visible.into_iter().enumerate() {
            let distance = (offset * length).round();
            let (left, top) = match self.axis {
                Axis::Horizontal => (distance, 0.),
                Axis::Vertical => (0., distance),
            };
            let panel = place(left, top, w, h)
                .id(("panel", key))
                .overflow_hidden()
                .child(content(key))
                .when(slot != 0, |v| {
                    v.child(gpui::div().id("outgoing").absolute().inset_0().occlude())
                });
            viewport = viewport.child(panel);
        }
        place(x, y, w, h).child(viewport)
    }
}

/// One spring controls the height, clipping and arrow of an expandable row.
#[derive(Clone, Copy, Debug)]
pub struct Disclosure {
    /// Visible fraction of the natural height.
    pub fraction: f32,
}
impl Disclosure {
    /// Vertical space reserved by this frame.
    pub fn height(self, full: f32) -> f32 {
        full * self.fraction
    }
    /// Lay out a trailing pane and the content beside it using the same progress.
    /// The drawer keeps its natural width as it enters. A narrow overlay leaves the body fixed.
    pub fn trailing(self, [x, y, w, h]: Rect, width: f32, gap: f32, docked: bool) -> (Rect, Rect) {
        let width = width.clamp(0., w.max(0.));
        let distance = (width + gap.max(0.)).min(w.max(0.));
        let shift = distance * self.fraction.clamp(0., 1.);
        let main = if docked { w - shift } else { w };
        (
            [x, y, main, h],
            [x + w - width + distance - shift, y, width, h],
        )
    }
    /// Angle for an arrow pointing right when closed and down when open.
    pub fn angle(self) -> f32 {
        std::f32::consts::FRAC_PI_2 * self.fraction
    }
    /// Reveal the original-size content without stretching its text.
    pub fn clip(self, [x, y, w, h]: Rect, content: Div) -> Div {
        place(x, y, w, self.height(h))
            .overflow_hidden()
            .child(place(0., 0., w, h).child(content))
    }
}

/// Transition state for one view. Each keyed control advances when the view draws it.
pub struct Transitions {
    /// Design snapshot for the current pass.
    design: Design,
    /// Monotonic frame timestamp.
    now: Instant,
    /// Elapsed frame time in seconds.
    dt: f32,
    /// Whether any displayed control needs another frame.
    moving: Cell<bool>,
    /// One motion state per control name.
    entries: RefCell<HashMap<ElementId, Entry>>,
}
/// Retain a control only while it belongs to the rendered view.
struct Entry {
    /// Kind of interpolation associated with this key.
    state: State,
    /// Used during this pass.
    seen: bool,
}
/// Distinct control types share scheduling and reduced-motion policy.
enum State {
    /// Selection or expansion progress.
    Value(Spring),
    /// Outgoing display values and their opacity springs, typed by the caller's key.
    Fade(Box<dyn Any>),
    /// Ordered content.
    Pages(Slide),
    /// Sliding controls share a timed selection track.
    Slider(Box<Track>),
}
impl Default for Transitions {
    /// Construct an empty view with no animation clock running.
    fn default() -> Self {
        Self {
            design: Design::default(),
            now: Instant::now(),
            dt: 0.,
            moving: Cell::new(false),
            entries: RefCell::default(),
        }
    }
}
impl Transitions {
    /// Begin a frame whose controls follow the same light-to-dark transition as its panels.
    pub fn begin_with_appearance(&mut self, d: &mut Design, now: Instant) {
        self.begin(*d, now);
        self.design.dark_mix = self.disclosure("appearance", d.dark()).fraction;
        d.dark_mix = self.design.dark_mix;
    }
    /// Begin once per render with the same design and instant as the view's other controls.
    pub fn begin(&mut self, design: Design, now: Instant) {
        self.design = design;
        self.dt = now.saturating_duration_since(self.now).as_secs_f32();
        self.now = now;
        self.moving.set(false);
        self.entries
            .get_mut()
            .retain(|_, e| std::mem::take(&mut e.seen));
    }
    /// Read and advance a keyed control exactly once per frame.
    fn sample<R>(
        &self,
        id: ElementId,
        initial: impl FnOnce() -> State,
        draw: impl FnOnce(&mut State, f32) -> (R, bool),
    ) -> R {
        let mut entries = self.entries.borrow_mut();
        let entry = entries.entry(id).or_insert_with(|| Entry {
            state: initial(),
            seen: false,
        });
        let dt = if entry.seen { 0. } else { self.dt };
        entry.seen = true;
        let (result, moving) = draw(&mut entry.state, dt);
        self.moving.set(self.moving.get() || moving);
        result
    }
    /// Move an indicator toward a row, column or other numeric target without overshoot.
    pub fn selection(&self, id: impl Into<ElementId>, target: f32) -> f32 {
        self.sample(
            id.into(),
            || State::Value(Spring::at(target)),
            |state, dt| {
                let State::Value(value) = state else {
                    panic!("each transition needs a distinct ID")
                };
                let moving = value.follow_menu(target, self.design, dt);
                (value.value, moving)
            },
        )
    }
    /// Animate an expandable item, including reversals before it settles.
    pub fn disclosure(&self, id: impl Into<ElementId>, open: bool) -> Disclosure {
        Disclosure {
            fraction: self.selection(id, f32::from(open)).clamp(0., 1.),
        }
    }
    /// Retain outgoing values during a crossfade. The first layer is the current
    /// value and should own any interaction. Reversing reuses the original layer.
    pub fn crossfade<T: PartialEq + 'static>(
        &self,
        id: impl Into<ElementId>,
        value: T,
    ) -> Vec<(Rc<T>, f32)> {
        type Layers<T> = Vec<(Rc<T>, Spring)>;
        self.sample(
            id.into(),
            || State::Fade(Box::new(Layers::<T>::new())),
            |state, dt| {
                let State::Fade(layers) = state else {
                    panic!("each transition needs a distinct ID")
                };
                let layers = layers
                    .downcast_mut::<Layers<T>>()
                    .expect("a crossfade key must keep the same value type");
                // Do not apply time spent on the previous value to the new fade.
                let dt = if layers.first().is_some_and(|(v, _)| **v == value) {
                    dt
                } else {
                    0.
                };
                if let Some(index) = layers.iter().position(|(v, _)| **v == value) {
                    layers.swap(0, index);
                } else {
                    let initial = f32::from(layers.is_empty());
                    layers.insert(0, (Rc::new(value), Spring::at(initial)));
                }
                let mut moving = false;
                for (index, (_, opacity)) in layers.iter_mut().enumerate() {
                    moving |= opacity.reveal(index == 0, self.design, dt);
                }
                layers.retain(|(_, opacity)| opacity.value > 0. || opacity.goal > 0.);
                // Further changes may arrive while earlier layers are still fading.
                let sum = layers.iter().map(|(_, opacity)| opacity.value).sum::<f32>();
                let result = layers
                    .iter()
                    .map(|(v, opacity)| (v.clone(), opacity.value / sum))
                    .collect();
                (result, moving)
            },
        )
    }

    /// Slide the selected panel along the specified axis, independent of the number of skipped tabs.
    pub fn panels(&self, id: impl Into<ElementId>, axis: Axis, selected: usize) -> Panels {
        let id = id.into();
        self.sample(
            id.clone(),
            || State::Pages(Slide::at(selected)),
            |state, dt| {
                let State::Pages(slide) = state else {
                    panic!("each transition needs a distinct ID")
                };
                slide.advance(selected, self.design, dt);
                (
                    slide.frame(id, axis).with_gap(self.design.gap()),
                    slide.position.moving(),
                )
            },
        )
    }
    /// Draw a segmented selector with matching hit regions. Pass no selection for an inactive row.
    pub fn strip(
        &self,
        id: impl Into<ElementId>,
        paint: &Paint,
        rect: Rect,
        labels: &[String],
        selected: Option<usize>,
        hover: impl Fn(usize) -> f32,
    ) -> (Strip, Div) {
        let d = self.design.scaled(rect[3] / self.design.outer());
        let strip = Strip::new(rect, d, labels.len());
        let node = self.strip_view(id, paint, strip, labels, selected, hover);
        (strip, node)
    }
    /// Draw a strip with caller-supplied cell geometry in a clipped viewport.
    /// Use the same translated strip to place the hit regions.
    pub fn strip_view(
        &self,
        id: impl Into<ElementId>,
        paint: &Paint,
        strip: Strip,
        labels: &[String],
        selected: Option<usize>,
        hover: impl Fn(usize) -> f32,
    ) -> Div {
        let d = self.design.scaled(strip.rect[3] / self.design.outer());
        let end = labels.len().saturating_sub(1) as f32;
        let goal = (selected.unwrap_or_default() as f32).min(end);
        self.slider(id.into(), Kind::Tab, d, goal, end, |track| {
            strip.attach(track, d);
            paint.with_design(d, |paint, _| {
                strip.paint(
                    paint,
                    track,
                    labels,
                    f32::from(selected.is_some()),
                    true,
                    hover,
                )
            })
        })
    }
    /// A switch with a centered track and a caller-supplied hit box.
    pub fn switch(
        &self,
        id: impl Into<ElementId>,
        paint: &Paint,
        [x, y, w, h]: Rect,
        on: bool,
        hover: f32,
    ) -> Div {
        let d = self.design;
        self.slider(id.into(), Kind::Switch, d, f32::from(on), 1., |track| {
            track.step = (d.switch_width() - d.switch_thumb() - d.inset()).max(0.);
            track.start = (w - track.step) / 2.;
            place(x, y, w, h).child(crate::widgets::switch(paint, track, h / 2., hover))
        })
    }
    /// Advance using the previous target before accepting a new selection.
    fn slider(
        &self,
        id: ElementId,
        kind: Kind,
        d: Design,
        goal: f32,
        end: f32,
        paint: impl FnOnce(&mut Track) -> Div,
    ) -> Div {
        let make = || Track::new(kind, goal, end, 0., 1., self.now);
        self.sample(
            id,
            || State::Slider(Box::new(make())),
            |state, _| {
                let State::Slider(track) = state else {
                    panic!("each transition needs a distinct ID")
                };
                if track.end != end || track.kind != kind {
                    **track = make()
                }
                track.design = d;
                track.update(self.now);
                if track.selected != goal {
                    track.choose(goal)
                }
                if d.reduced {
                    track.update(self.now)
                }
                (paint(track), track.moving())
            },
        )
    }
    /// Whether an intermediate frame remains visible.
    pub fn moving(&self) -> bool {
        self.moving.get()
    }
    /// Request a frame only while a displayed transition is active.
    pub fn end(&self, window: &mut Window) {
        if self.moving() && window.is_visible() {
            window.request_animation_frame()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The strip and its parent use the same palette even when the first frame opens dark.
    #[test]
    fn design_first_dark_frame_and_reversals_share_one_palette() {
        let mut motion = Transitions::default();
        let mut d = Design::default();
        d.reduced = true;
        d.backdrop = 1;
        let mut now = Instant::now();
        for (reduced, backdrop) in [
            (true, 1),
            (false, 0),
            (false, 0),
            (false, 1),
            (false, 1),
            (true, 0),
        ] {
            d.reduced = reduced;
            d.backdrop = backdrop;
            motion.begin_with_appearance(&mut d, now);
            assert_eq!(motion.design.dark_mix, d.dark_mix);
            if reduced {
                assert_eq!(d.dark_mix, backdrop as f32);
            }
            now += std::time::Duration::from_millis(16);
        }
    }
    /// A docked pane never crosses the main content while opening or reversing.
    #[test]
    fn both_sides_of_a_split_follow_the_same_disclosure() {
        let bounds = [16., 32., 760., 480.];
        for fraction in [0., 0.2, 0.75, 1., 0.4, 0.] {
            let d = Disclosure { fraction };
            let (body, pane) = d.trailing(bounds, 240., 12., true);
            assert!((pane[0] - body[0] - body[2] - 12.).abs() < 0.001);
            assert_eq!(pane[2], 240.);
            assert_eq!(body[2], 760. - 252. * fraction);
            assert_eq!(d.trailing(bounds, 240., 12., false).0, bounds);
        }
    }
    /// The same leading edge separates consecutive pages for either axis.
    #[test]
    fn a_skip_moves_one_viewport_and_reverses_without_a_jump() {
        for axis in [Axis::Horizontal, Axis::Vertical] {
            let mut slide = Slide::at(0);
            let frame = |s: &Slide| s.frame("pages".into(), axis).visible;
            let d = Design::default();
            slide.advance(7, d, 9.);
            assert_eq!(frame(&slide), [(7, 1.), (0, 0.)]);
            slide.advance(7, d, d[crate::Param::Settle] / 4000.);
            let visible = frame(&slide);
            assert!(visible[0].1 > 0. && visible[0].1 < 1.);
            assert_eq!(visible[0].1 - visible[1].1, 1.);
            slide.advance(0, d, 0.);
            assert_eq!(frame(&slide), [visible[1], visible[0]]);
            slide.advance(0, d, 1.);
            assert_eq!(frame(&slide), [(0, 0.)]);
        }
    }

    /// At most two neighbors are on screen, plus a pending destination.
    #[test]
    fn interrupted_motion_preserves_the_visible_pair_and_finishes_at_the_latest_request() {
        let d = Design::default();
        let mut slide = Slide::at(2);
        for goal in [5, 7, 4, 12, 1, 9, 10, 3] {
            let before = slide.frame("view".into(), Axis::Vertical).visible;
            slide.advance(goal, d, 0.);
            let after = slide.frame("view".into(), Axis::Vertical).visible;
            for entry in before.into_iter().filter(|(_, offset)| offset.abs() < 1.) {
                assert!(after.contains(&entry))
            }
            assert!(slide.slots.len() <= 3);
            slide.advance(goal, d, 1. / 60.);
        }
        slide.advance(3, d, 1.);
        assert_eq!(slide.slots, [(3, 0.)]);
        assert!(!slide.position.moving());
    }
    /// Interruption keeps the previous weights, even when a third label appears.
    #[test]
    fn crossfade_preserves_an_interrupted_frame_and_drops_stale_layers() {
        let mut motion = Transitions::default();
        let mut design = Design::default();
        let start = Instant::now();
        motion.begin(design, start);
        assert_eq!(motion.crossfade("item", "a"), vec![(Rc::new("a"), 1.)]);
        assert!(!motion.moving());
        let draw = |motion: &mut Transitions, ms, key: &'static str| {
            motion.begin(design, start + std::time::Duration::from_millis(ms));
            let weights = motion.crossfade("item", key);
            assert_eq!(weights, motion.crossfade("item", key));
            assert_eq!(*weights[0].0, key);
            assert!((weights.iter().map(|(_, w)| w).sum::<f32>() - 1.).abs() < 1e-5);
            weights
        };
        assert_eq!(draw(&mut motion, 1000, "b")[0].1, 0.);
        let mid = draw(&mut motion, 1050, "b");
        assert!(mid[0].1 > 0. && mid[0].1 < 1.);
        let reversed = draw(&mut motion, 1067, "a");
        assert_eq!(mid[0], reversed[1]);
        for i in 0..60 {
            let key = ["a", "b", "c"][i % 3];
            draw(&mut motion, 1100 + i as u64 * 16, key);
        }
        assert_eq!(draw(&mut motion, 3100, "c"), vec![(Rc::new("c"), 1.)]);
        assert!(!motion.moving());
        design.reduced = true;
        motion.begin(design, start + std::time::Duration::from_secs(4));
        assert_eq!(motion.crossfade("item", "d"), vec![(Rc::new("d"), 1.)]);
        assert!(!motion.moving());
    }

    /// A disclosure's clip and indicator reverse together and settle without overshoot.
    #[test]
    fn disclosure_is_continuous_and_independent_of_other_controls() {
        let now = Instant::now();
        let d = Design::default();
        let mut m = Transitions::default();
        let mut frame = |ms, open| {
            m.begin(d, now + std::time::Duration::from_millis(ms));
            let row = m.disclosure("a", open);
            assert_eq!(m.disclosure("b", false).height(40.), 0.);
            assert_eq!(row.fraction, m.disclosure("a", open).fraction);
            (row, m.moving())
        };
        assert!(!frame(0, false).1);
        assert_eq!(frame(1000, true).0.height(80.), 0.);
        let mid = frame(1050, true).0;
        assert!(mid.height(80.) > 0. && mid.height(80.) < 80.);
        assert_eq!(mid.angle(), mid.fraction * std::f32::consts::FRAC_PI_2);
        assert_eq!(frame(1050, false).0.fraction, mid.fraction);
        assert!(frame(1066, false).0.fraction < mid.fraction);
        assert!(!frame(2050, false).1);
    }
    /// Reduced motion snaps both kinds of animation. An absent control cannot keep the view awake.
    #[test]
    fn reduced_motion_and_unmount_leave_no_frame_pending() {
        let mut d = Design::default();
        let mut m = Transitions::default();
        let now = Instant::now();
        m.begin(d, now);
        m.panels("nav", Axis::Vertical, 0);
        m.disclosure("item", false);
        m.begin(d, now);
        m.panels("nav", Axis::Vertical, 1);
        m.disclosure("item", true);
        assert!(m.moving());
        d.reduced = true;
        m.begin(d, now);
        assert_eq!(m.panels("nav", Axis::Vertical, 1).visible, [(1, 0.)]);
        assert_eq!(m.disclosure("item", true).fraction, 1.);
        assert!(!m.moving());
        m.begin(d, now);
        m.begin(d, now);
        assert!(m.entries.get_mut().is_empty());
    }
}
