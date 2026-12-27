//! Scrolling, keyboard selection and pointer intent for cascading menus.
use super::*;
use crate::design::{Design, Param::*};
use motion::Spring;

/// Continuous scrolling and eased wheel steps for one axis.
#[derive(Default)]
pub struct Wheel {
    /// Animated scroll offset.
    pub axis: Spring,
    /// Largest allowed offset.
    pub max: f32,
    /// Smallest allowed offset.
    pub min: f32,
    /// Opacity of the scrollbar grip.
    pub thumb: Spring,
    /// The pointer is inside this scroll region's edge strip.
    nearby: bool,
    /// Deadline for fading the grip.
    hide_at: Option<Instant>,
    /// Time of the first discrete step.
    start: Option<Instant>,
    /// An automatic selection reveal follows the control's settling time.
    revealing: bool,
    /// Pointer offset inside the captured grip.
    pub drag: Option<f32>,
}
impl Wheel {
    /// Current scroll position in points.
    pub fn position(&self) -> f32 {
        self.axis.value
    }
    /// Opacity of a transient scroll indicator. A fitting view has no grip.
    pub fn indicator(&self) -> f32 {
        if self.max <= self.min {
            0.
        } else if self.drag.is_some() {
            1.
        } else {
            self.thumb.value.clamp(0., 1.)
        }
    }
    /// Pointer proximity reveals the indicator without scrolling or scheduling an idle timer.
    pub fn set_nearby(&mut self, nearby: bool) {
        self.nearby = nearby && self.max > self.min;
    }
    /// Scroll toward an absolute position.
    pub fn seek(&mut self, pos: f32) {
        self.start = Some(Instant::now());
        self.revealing = false;
        self.axis.goal = pos
    }
    /// Bring a selection into view in time with its highlight.
    pub fn reveal(&mut self, position: f32) {
        self.seek(position);
        self.revealing = true;
    }
    /// Stop scrolling at the current offset and dismiss the grip and its timer.
    pub fn cancel(&mut self) {
        self.nearby = false;
        self.drag = None;
        self.axis = Spring::at(self.position());
        self.start = None;
        self.revealing = false;
        self.hide_at = None;
        self.thumb = Spring::default();
    }
    /// Scroll by a signed amount, applying trackpad deltas directly.
    pub fn bump(&mut self, amount: f32, continuous: bool, d: Design) {
        self.revealing = false;
        if continuous {
            self.start = None;
        } else if !self.axis.moving() {
            self.start = Some(Instant::now());
        }
        let base = if continuous {
            self.position()
        } else {
            self.axis.goal
        };
        let to = (base + amount).clamp(self.min, self.max);
        self.axis.goal = to;
        if continuous || d.reduced {
            self.axis = Spring::at(to)
        }
        self.hide_at = Some(Instant::now() + std::time::Duration::from_secs_f32(d[Fade] / 1000.));
    }
    /// Advance pending transitions and report whether to request a frame.
    pub fn advance(&mut self, bounds: (f32, f32), dt: f32, d: Design, now: Instant) -> bool {
        let dt = self.start.take().map_or(dt, |t| {
            dt.min(now.saturating_duration_since(t).as_secs_f32())
        });
        (self.min, self.max) = bounds;
        if self.max <= self.min {
            self.axis = Spring::at(self.min);
            self.cancel();
            return false;
        }
        self.axis.goal = self.axis.goal.clamp(self.min, self.max);
        if d.reduced || d[Glide] == 0. || self.drag.is_some() {
            self.axis = Spring::at(self.axis.goal)
        } else if self.revealing {
            self.axis.step(dt, d.settling_rate(), 1.)
        } else {
            self.axis
                .step(dt, crate::metrics::CRITICAL_RATE / (d[Glide] / 1000.), 1.)
        }
        self.axis.value = self.axis.value.clamp(self.min, self.max);
        self.revealing &= self.axis.moving();
        self.hide_at = self.hide_at.filter(|&t| t > now);
        let show = self.nearby || self.drag.is_some() || self.hide_at.is_some();
        d.response(&mut self.thumb, f32::from(show), dt);
        self.axis.moving() || self.thumb.moving()
    }
    /// Next deadline that needs a redraw when otherwise idle.
    pub fn wake_up(&self) -> Option<Instant> {
        self.hide_at
    }
}

/// A possible new parent row while the pointer approaches its child.
#[derive(Clone, Copy)]
struct Pending {
    /// Index of the candidate parent.
    next: usize,
    /// Horizontal coordinate when the pointer entered this row.
    entry: f32,
    /// Time at which the row may switch.
    deadline: Instant,
    /// Whether pointer grace has already been applied.
    checked: bool,
}
/// The visible child at the instant its parent changes.
#[derive(Clone, Copy)]
struct Outgoing {
    /// Category whose text is still on screen.
    group: usize,
    /// Row count including a partially resized panel.
    rows: f32,
    /// Opening progress at the point of interruption.
    visibility: f32,
    /// Current text opacity if another row interrupts this transition.
    labels: f32,
}

/// Selection, navigation and animation state for a cascading menu.
#[derive(Default)]
pub struct Branches {
    /// Number of selectable children in each parent. A zero denotes a leaf.
    counts: Vec<usize>,
    /// Whether the menu accepts input.
    pub open: bool,
    /// Active parent row.
    pub active: usize,
    /// Highlighted child row.
    pub child: Option<usize>,
    /// Committed parent and child indices.
    pub selected: Option<(usize, usize)>,
    /// Opening and closing progress.
    pub fade: Spring,
    /// Animated parent selection.
    pub slide: Spring,
    /// Progress of the change from the outgoing child to the active child.
    pub reveal: Spring,
    /// Present only while replacing a visible child.
    outgoing: Option<Outgoing>,
    /// Animated child selection.
    pub mark: Spring,
    /// Whether the flyout opens to the left.
    pub left: bool,
    /// Most recent pointer x coordinate.
    pub pointer: f32,
    /// Visible child edge as x, top and bottom in window coordinates.
    pub edge: [f32; 3],
    /// Previous point used for pointer direction.
    last: Option<[f32; 2]>,
    /// Whether keyboard selection is active.
    pub keyboard: bool,
    /// Delayed change of parent, if any.
    pending: Option<Pending>,
}
impl Branches {
    /// Supply one child count for each parent, in display order.
    pub fn new(counts: impl IntoIterator<Item = usize>) -> Self {
        Self {
            counts: counts.into_iter().collect(),
            ..Self::default()
        }
    }
    /// Do not bind new labels to stale hit regions if a client changes its data.
    pub(crate) fn matches(&self, items: &[Vec<String>]) -> bool {
        self.counts.iter().copied().eq(items.iter().map(Vec::len))
    }
    /// Number of child entries for a category. A missing entry is a leaf.
    pub fn children(&self, group: usize) -> usize {
        self.counts.get(group).copied().unwrap_or(0)
    }
    /// Open the most recently selected category if there is one.
    pub fn show(&mut self) {
        if self.counts.is_empty() {
            return;
        }
        self.open = true;
        self.outgoing = None;
        self.reveal = self.fade;
        self.last = None;
        self.pending = None;
        self.keyboard = false;
        self.active = self.selected.map_or(0, |p| p.0);
        self.slide = Spring::at(self.active as f32);
        self.child = None;
    }
    /// Cancel pending intent and close the menu.
    pub fn close(&mut self) {
        self.edge = [0.; 3];
        self.pending = None;
        self.open = false;
        self.last = None;
        self.keyboard = false;
    }
    /// Commit a child or a direct parent action.
    pub fn select(&mut self, i: usize) {
        if !self.open || i >= self.children(self.active).max(1) {
            return;
        }
        self.selected = Some((self.active, i));
        self.close()
    }
    /// Change the selected parent while preserving the outgoing frame.
    pub fn switch(&mut self, next: usize) {
        if next >= self.counts.len() {
            return;
        }
        self.pending = None;
        self.child = None;
        if next == self.active {
            return;
        }
        let group = self.visible_group();
        let visibility = self.visibility();
        self.outgoing = (visibility > 0. && self.has_children(group)).then(|| Outgoing {
            group,
            rows: self.displayed_rows(),
            labels: self.label_opacity(),
            visibility,
        });
        self.active = next;
        self.reveal = Spring::default();
    }

    /// Keep the old labels until the new labels can replace them without overlap.
    pub fn visible_group(&self) -> usize {
        if let Some(old) = self.outgoing
            && (!self.has_children(self.active) || self.reveal.value < 0.5)
        {
            return old.group;
        }
        self.active
    }

    /// Fade old labels out before introducing the new ones. A reversal to
    /// the currently visible category restores those labels in place.
    pub fn label_opacity(&self) -> f32 {
        let Some(old) = self.outgoing else { return 1. };
        if !self.has_children(self.active) {
            return old.labels;
        }
        let t = self.reveal.value;
        if self.active == old.group {
            return old.labels + (1. - old.labels) * t;
        }
        if t < 0.5 {
            old.labels * (1. - 2. * t)
        } else {
            2. * t - 1.
        }
    }

    /// A branch without a submenu fades out the outgoing panel.
    fn visibility(&self) -> f32 {
        let goal = f32::from(self.has_children(self.active));
        let start = self.outgoing.map_or(0., |old| old.visibility);
        start + (goal - start) * self.reveal.value
    }

    /// Do not apply the same opening fade twice.
    pub fn child_opacity(&self) -> f32 {
        self.fade.value.min(self.visibility())
    }

    /// Pitch used to draw and hit-test the visible child rows.
    pub fn child_pitch(&self, nominal: f32) -> f32 {
        let count = self.children(self.visible_group()).max(1) as f32;
        nominal * (self.displayed_rows() / count).min(1.)
    }

    /// Interpolate the frame height without moving the row hit boxes independently.
    fn displayed_rows(&self) -> f32 {
        let count = self.children(self.active) as f32;
        match self.outgoing {
            Some(old) if count == 0. => old.rows,
            Some(old) => old.rows + (count - old.rows) * self.reveal.value,
            None => count,
        }
    }
    /// Whether a category opens a child panel.
    pub fn has_children(&self, i: usize) -> bool {
        self.children(i) > 0
    }
    /// Lay out the child once. Hit testing uses the near edge of the same
    /// animated rectangle after translation and clipping to the sheet.
    pub fn place_child(
        &mut self,
        parent: [f32; 4],
        size: f32,
        gap: f32,
        origin: [f32; 2],
        viewport: [f32; 2],
    ) -> [f32; 4] {
        let [x, y, width, _] = parent;
        let [ox, oy] = origin;
        let [view_width, view_height] = viewport;
        let height = self.displayed_rows() * size + 2. * gap;
        let right = x + width;
        let space_right = view_width - (ox + right);
        let space_left = ox + x;
        self.left = space_right < width + gap && space_left > space_right;
        let separation = gap * self.visibility();
        let left = if self.left {
            x - width - separation
        } else {
            right + separation
        };
        let low = gap - oy;
        let high = (view_height - oy - height - gap).max(low);
        let top = (y + self.slide.value * size).clamp(low, high);
        let rect = [left, top, width, height];
        let near = ox + left + if self.left { width } else { 0. };
        let start = (oy + top).max(0.);
        let end = (oy + top + height).min(view_height);
        self.edge = if self.open
            && self.child_opacity() > 0.
            && self.has_children(self.active)
            && near >= 0.
            && near <= view_width
            && end > start
        {
            [near, start, end]
        } else {
            [0.; 3]
        };
        rect
    }

    /// Compare the ray through the two latest pointer positions with the
    /// slopes to the visible top and bottom. Positive run points toward the
    /// child on either side. Cross multiplication avoids a vertical division.
    fn reaches_child(&self, from: [f32; 2], at: [f32; 2], tolerance: f32) -> bool {
        let [edge, top, bottom] = self.edge;
        let [x, y] = at;
        let sign = if self.left { -1. } else { 1. };
        let run = (x - from[0]) * sign;
        let remaining = (edge - x) * sign;
        if bottom <= top || run <= 0. || remaining < 0. {
            return false;
        }
        let rise = (y - from[1]) * remaining;
        (top - y - tolerance) * run <= rise && rise <= (bottom - y + tolerance) * run
    }
    // Use the actual edge of the open child, including its vertical clamp.
    // A vertical movement, a reversal or leaving a leaf has no ambiguity.
    /// Process the next point in window coordinates over a parent row.
    pub fn hover(&mut self, i: usize, at: [f32; 2], now: Instant, d: Design) {
        if !self.open {
            return;
        }
        let x = at[0];
        let last = self.last.replace(at);
        self.pointer = x;
        self.keyboard = false;
        self.child = None;
        if self.active == i {
            self.pending = None;
            return;
        }
        if last == Some(at) && self.pending.is_some_and(|p| p.next == i) {
            return;
        }
        let aiming = last.is_some_and(|from| self.reaches_child(from, at, d[Intent]));
        if !self.has_children(self.active) || !aiming || d[Branch] <= 0. {
            self.switch(i);
            return;
        }
        if self.pending.is_some_and(|p| p.next == i) {
            return;
        }
        self.pending = Some(Pending {
            next: i,
            entry: x,
            deadline: now + std::time::Duration::from_secs_f32(d[Branch] / 1000.),
            checked: false,
        });
    }
    /// Cancel the pending selection when leaving its row.
    pub fn leave(&mut self, i: usize) {
        if self.pending.is_some_and(|v| v.next == i) {
            self.pending = None
        }
    }
    /// Keep the current parent and highlight a child.
    pub fn enter_child(&mut self, i: usize) {
        if !self.open || i >= self.children(self.active) {
            return;
        }
        self.pending = None;
        self.keyboard = false;
        self.child = Some(i);
        self.last = None;
    }
    /// Next deadline that needs a redraw when otherwise idle.
    pub fn wake_up(&self) -> Option<Instant> {
        self.pending.map(|p| p.deadline)
    }
    /// Advance pending transitions and report whether to request a frame.
    pub fn advance(&mut self, d: Design, now: Instant, dt: f32) -> bool {
        if let Some(mut p) = self.pending
            && now >= p.deadline
        {
            let heading = if self.left {
                self.pointer < p.entry
            } else {
                self.pointer > p.entry
            };
            if !p.checked && heading && d[Grace] > 0. {
                p.deadline += std::time::Duration::from_secs_f32(d[Grace] / 1000.);
                p.checked = true;
                self.pending = Some(p)
            } else {
                self.switch(p.next)
            }
        }
        let running = self.fade.reveal(self.open, d, dt)
            | self
                .reveal
                .reveal(self.open || self.outgoing.is_some(), d, dt)
            | self.slide.follow_menu(self.active as f32, d, dt)
            | self.mark.follow_menu(self.child.unwrap_or(0) as f32, d, dt);
        if self.reveal.value == 1. || !self.open && self.fade.value == 0. {
            self.outgoing = None;
        }
        running
    }
    /// Handle arrow keys, Enter, Space and Escape.
    pub fn key(&mut self, k: &str) {
        if !self.open || self.counts.is_empty() {
            return;
        }
        self.keyboard = true;
        self.last = None;
        self.pending = None;
        let n = self.children(self.active);
        if n == 0 {
            self.child = None;
            if matches!(k, "enter" | "space") {
                self.select(0);
                return;
            }
        }
        match k {
            "up" | "down" => {
                if let Some(c) = self.child {
                    self.child = Some(if k == "up" {
                        (c + n - 1) % n
                    } else {
                        (c + 1) % n
                    })
                } else {
                    let m = self.counts.len();
                    self.switch(if k == "up" {
                        (self.active + m - 1) % m
                    } else {
                        (self.active + 1) % m
                    })
                }
            }
            "right" if n > 0 => self.child = Some(0),
            "left" => self.child = None,
            "enter" | "space" => {
                if let Some(i) = self.child {
                    self.select(i)
                } else {
                    self.child = Some(0)
                }
            }
            "escape" => self.close(),
            _ => (),
        }
    }
}

#[cfg(test)]
/// Several submenu heights and one direct action.
fn test_menu() -> Branches {
    Branches::new([6, 4, 5, 0])
}
/// Regression checks.
#[cfg(test)]
mod tests {
    use super::*;
    /// Moving toward either flyout defers switch and entering cancels it.
    #[test]
    fn moving_toward_either_flyout_defers_switch_and_entering_cancels_it() {
        let d = Design::default();
        let now = Instant::now();
        let switch = now + std::time::Duration::from_millis(d[Branch] as u64);
        let late = switch + std::time::Duration::from_millis(d[Grace] as u64 + 1);
        for left in [false, true] {
            let mut b = Branches {
                left,
                ..test_menu()
            };
            b.show();
            let from = if left { 36. } else { 4. };
            b.edge = [if left { 0. } else { 40. }, 0., 50.];
            b.hover(0, [from, 10.], now, d);
            b.hover(1, [20., 18.], now, d);
            b.advance(d, switch - std::time::Duration::from_millis(1), 0.);
            assert_eq!(b.active, 0);
            b.pointer = if left { 16. } else { 24. };
            b.advance(d, switch, 0.);
            assert_eq!(b.active, 0);
            b.enter_child(1);
            b.advance(d, late, 0.);
            assert_eq!(b.active, 0);
            b.hover(0, [from, 10.], now, d);
            b.hover(1, [20., 18.], now, d);
            b.advance(d, late, 0.);
            assert_eq!(b.active, 1);
            b.hover(1, [from, 10.], now, d);
            b.hover(2, [20., 18.], now, d);
            b.close();
            b.advance(d, late, 0.);
            assert_eq!(b.active, 1);
        }
    }
    /// Pixels interrupt wheel motion and bounds absorb excess.
    #[test]
    fn pixels_interrupt_wheel_motion_and_bounds_absorb_excess() {
        let mut w = Wheel::default();
        let mut d = Design::default();
        let t = Instant::now();
        w.advance((0., 100.), 0., d, t);
        w.bump(60., false, d);
        w.advance(
            (0., 100.),
            0.016,
            d,
            Instant::now() + std::time::Duration::from_millis(16),
        );
        assert!(w.position() > 0. && w.position() < 60.);
        let p = w.position();
        w.bump(20., true, d);
        assert_eq!(w.position(), p + 20.);
        w.bump(120., false, d);
        assert_eq!(w.axis.goal, 100.);
        w.bump(-12., false, d);
        assert_eq!(w.axis.goal, 88.);
        d.reduced = true;
        w.bump(-40., false, d);
        assert_eq!(w.position(), 48.);
    }
}

/// Checks for wheel start.
#[cfg(test)]
mod wheel_start {
    use super::*;
    /// First notch does not spend time from before the event.
    #[test]
    fn first_notch_does_not_spend_time_from_before_the_event() {
        let d = Design::default();
        let mut a = Wheel::default();
        a.advance((0., 200.), 0., d, Instant::now());
        a.bump(70., false, d);
        a.advance((0., 200.), 8., d, Instant::now());
        assert!(a.position() < 1., "first frame jumped to {}", a.position());
        a.advance(
            (0., 200.),
            0.05,
            d,
            Instant::now() + std::time::Duration::from_millis(50),
        );
        assert!(a.position() > 1. && a.position() < 70.);
    }
}

/// Checks for direct menu regression.
#[cfg(test)]
mod direct_menu_regression {
    use super::*;
    /// Straight down changes branch on entry.
    #[test]
    fn straight_down_changes_branch_on_entry() {
        let d = Design::default();
        let t = Instant::now();
        let mut b = test_menu();
        b.show();
        b.edge = [60., 0., 120.];
        b.hover(0, [20., 20.], t, d);
        b.hover(1, [20., 45.], t, d);
        assert_eq!(
            b.active, 1,
            "vertical movement cannot trigger a grace period"
        );
        assert!(b.wake_up().is_none());
    }
}

/// Checks for leaf tests.
#[cfg(test)]
mod leaf_tests {
    use super::*;
    /// A leaf has no guard or empty keyboard destination.
    #[test]
    fn a_leaf_has_no_guard_or_empty_keyboard_destination() {
        let mut tree = test_menu();
        tree.show();
        let d = Design::default();
        let now = Instant::now();
        let leaf = tree.counts.iter().position(|n| *n == 0).unwrap();
        tree.switch(leaf);
        tree.key("right");
        assert!(tree.child.is_none());
        tree.edge = [100., 0., 200.];
        tree.hover(leaf, [0., 50.], now, d);
        tree.hover(1, [60., 40.], now, d);
        assert_eq!(tree.active, 1);
        assert!(tree.wake_up().is_none());
        tree.switch(leaf);
        tree.key("enter");
        assert_eq!(tree.selected, Some((leaf, 0)));
    }
}

/// Checks for popup motion.
#[cfg(test)]
mod popup_motion {
    use super::*;

    /// Opening, closing and switching a menu cannot depend on tab overshoot.
    #[test]
    fn popup_transitions_do_not_reverse_or_cross_their_targets() {
        let now = Instant::now();
        for bounce in [false, true] {
            for hz in [60, 120] {
                let mut d = Design::default();
                d.bounce = bounce;
                d[crate::design::Param::Overshoot] = 25.;
                let mut tree = test_menu();
                tree.show();
                tree.switch(1);
                for expanded in [true, false, true] {
                    if expanded {
                        tree.show();
                        tree.switch(1);
                    } else {
                        tree.close();
                    }
                    for _ in 0..hz {
                        let start = tree.fade.value;
                        tree.advance(d, now, 1. / hz as f32);
                        let end = tree.fade.value;
                        assert!((0.0..=1.).contains(&end), "menu exceeded bounds {end}");
                        assert!(if expanded { end >= start } else { end <= start });
                        assert!((0.0..=1.).contains(&tree.reveal.value));
                        assert!((0.0..=1.).contains(&tree.slide.value));
                    }
                    assert_eq!(tree.fade.value, f32::from(expanded));
                }
            }
        }
    }
}

/// A submenu can be steeply below or above the pointer on either side.
#[cfg(test)]
mod aim_tests {
    use super::*;

    /// Move from the old parent into the next row along a known slope.
    fn cross_row(left: bool, top: f32, bottom: f32, rise: f32) -> Branches {
        let t = Instant::now();
        let mut tree = Branches {
            left,
            ..test_menu()
        };
        let mut d = Design::default();
        d[Intent] = 0.;
        let sign = if left { -1. } else { 1. };
        tree.show();
        tree.edge = [100. + sign * 20., top, bottom];
        tree.hover(0, [100., 100.], t, d);
        tree.hover(1, [100. + sign * 5., 100. + rise], t, d);
        tree
    }

    /// A 3:1 path hits a near, tall panel but misses a short one.
    #[test]
    fn the_visible_span_sets_both_angle_limits() {
        for left in [false, true] {
            for step in [-15., 15.] {
                let mut hit = cross_row(left, 40., 160., step);
                assert_eq!(hit.active, 0, "a steep path reaches the submenu edge");
                assert!(hit.wake_up().is_some());
                hit.enter_child(2);
                assert!(hit.wake_up().is_none());
                let miss = cross_row(left, 41., 159., step);
                assert_eq!(miss.active, 1);
                assert!(miss.wake_up().is_none());
            }
        }
    }

    /// Vertical navigation, retreat and a projected miss take effect immediately.
    #[test]
    fn changing_direction_breaks_grace_immediately() {
        for left in [false, true] {
            for (ahead, y) in [(5., 128.), (4., 114.), (6., 150.)] {
                let mut b = cross_row(left, 40., 160., 15.);
                assert_eq!(b.active, 0);
                let x = if left { 100. - ahead } else { 100. + ahead };
                b.hover(1, [x, y], Instant::now(), Design::default());
                assert_eq!(b.active, 1);
                assert!(b.wake_up().is_none());
            }
            assert_eq!(cross_row(left, 30., 60., 2.).active, 1);
        }
    }
}

/// Verify that painting and pointer intent use identical animated bounds.
#[cfg(test)]
mod flyout_layout {
    use super::*;

    /// The first clipped panel is approached from the left. The second
    /// opens on the opposite side with an upward shift to fit the sheet.
    #[test]
    fn moving_and_clipped_panels_use_the_visible_span() {
        let mut b = test_menu();
        b.show();
        b.fade.value = 1.;
        b.reveal.value = 0.5;
        let panel = [15., 80., 80., 100.];
        let rect = b.place_child(panel, 24., 6., [5., -20.], [220., 100.]);
        assert!(!b.left);
        assert_eq!(b.edge, [103., 6., 100.]);
        assert_eq!(b.edge[0], rect[0] + 5.);
        assert!(b.reaches_child([96., 45.], [98., 55.], 0.));
        assert!(!b.reaches_child([96., 75.], [98., 85.], 0.));
        b.reveal.value = 1.;
        let rect = b.place_child(panel, 24., 6., [95., 50.], [200., 200.]);
        assert!(b.left);
        assert_eq!(b.edge, [104., 38., 194.]);
        assert_eq!(b.edge[0], rect[0] + rect[2] + 95.);
        assert!(b.reaches_child([110., 60.], [108., 54.], 0.));
        assert!(!b.reaches_child([110., 60.], [108., 52.], 0.));
        b.reveal.value = 0.;
        b.place_child(panel, 24., 6., [95., 50.], [200., 200.]);
        assert!(!b.reaches_child([110., 60.], [108., 54.], 0.));
    }
}

/// Simulate an idle window being woken by the pending row's timer.
#[cfg(test)]
mod stopped_pointer {
    use super::*;

    /// Visible panels must not jump in either dimension on a change of parent.
    #[test]
    fn adjacent_child_panels_share_the_first_frame() {
        let now = Instant::now();
        let d = Design::default();
        let mut b = test_menu();
        b.show();
        let position = |b: &mut Branches| {
            b.place_child(
                [40., 60., 120., 130.],
                d.list_row(),
                d.inset(),
                [0.; 2],
                [600., 600.],
            )
        };
        b.advance(d, now, 0.);
        b.advance(d, now, 1.);
        let first = position(&mut b);
        b.switch(1);
        b.advance(d, now, 1.);
        assert_eq!(first, position(&mut b));
        b.advance(d, now, 1. / 30.);
        let during = position(&mut b);
        b.advance(d, now, 1.);
        let end = position(&mut b);
        assert!(first[1] < during[1] && during[1] < end[1]);
        assert!(first[3] > during[3] && during[3] > end[3]);
        assert_eq!(end[1], first[1] + d.list_row());
        assert!(!b.advance(d, now, 1. / 60.));
    }

    /// Changing direction before a handoff finishes must not flash a label.
    #[test]
    fn reversing_while_labels_fade_keeps_the_current_frame() {
        let d = Design::default();
        let now = Instant::now();
        for next in [0, 2, 3] {
            let mut b = test_menu();
            b.show();
            b.advance(d, now, 0.);
            b.advance(d, now, 1.);
            b.key("down");
            b.advance(d, now, 0.);
            b.advance(d, now, 1. / 30.);
            let before = (b.visible_group(), b.label_opacity(), b.displayed_rows());
            b.switch(next);
            b.advance(d, now, 0.);
            assert_eq!(
                before,
                (b.visible_group(), b.label_opacity(), b.displayed_rows())
            );
            b.advance(d, now, 1.);
            assert_eq!(b.visible_group(), next);
            assert_eq!(b.child_opacity(), f32::from(b.has_children(next)));
        }
    }
    /// Reduced motion keeps the intent delay but finishes the handoff on the wake frame.
    #[test]
    fn reduced_motion_preserves_the_decision_and_skips_the_transition() {
        let mut d = Design::default();
        d.reduced = true;
        let now = Instant::now();
        let mut b = test_menu();
        b.show();
        b.advance(d, now, 0.);
        b.edge = [100., 0., 180.];
        b.hover(0, [70., 20.], now, d);
        b.hover(1, [80., 40.], now, d);
        let deadline = b.wake_up().expect("preserve pointer aim");
        b.advance(d, now, 0.);
        assert_eq!(b.active, 0);
        assert!(!b.advance(d, deadline, 0.));
        assert_eq!(
            (
                b.active,
                b.visible_group(),
                b.slide.value,
                b.child_opacity()
            ),
            (1, 1, 1., 1.)
        );
        assert!(b.outgoing.is_none());
        b.key("right");
        b.key("down");
        b.key("enter");
        assert_eq!(b.selected, Some((1, 1)));
        assert!(!b.advance(d, deadline, 0.));
        assert_eq!(b.child_opacity(), 0.);
    }

    /// The final label must fit as the parent changes in either direction.
    #[test]
    fn the_last_label_stays_inside_the_moving_frame() {
        let d = Design::default();
        let now = Instant::now();
        let mut b = test_menu();
        b.show();
        b.advance(d, now, 0.);
        b.advance(d, now, 1.);
        for next in [1, 0, 2, 1] {
            b.switch(next);
            for _ in 0..60 {
                b.advance(d, now, 1. / 120.);
                let rect = b.place_child(
                    [40., 60., 120., 130.],
                    d.list_row(),
                    d.inset(),
                    [0.; 2],
                    [600., 600.],
                );
                let count = b.children(b.visible_group()) as f32;
                let used = b.child_pitch(d.list_row()) * count + 2. * d.inset();
                assert!(
                    used <= rect[3] + 0.001,
                    "labels need {used} pt in a {} pt panel",
                    rect[3]
                );
            }
            assert_eq!(b.child_pitch(d.list_row()), d.list_row());
        }
    }

    /// The dwell interval belongs to the old row, including optional pointer grace.
    #[test]
    fn dwell_is_not_animation_time() {
        for extra in [false, true] {
            let d = Design::default();
            let now = Instant::now();
            let mut b = test_menu();
            b.show();
            b.fade.value = 1.;
            b.reveal.value = 1.;
            b.edge = [100., 0., 180.];
            b.hover(0, [70., 20.], now, d);
            b.hover(1, [80., 40.], now, d);
            let mut deadline = b.wake_up().unwrap();
            if extra {
                b.hover(1, [84., 45.], now, d);
                b.advance(d, deadline, 0.);
                assert_eq!(b.active, 0);
                deadline = b.wake_up().unwrap();
            }
            let elapsed = deadline.duration_since(now).as_secs_f32();
            assert!(b.advance(d, deadline, elapsed));
            assert_eq!(b.active, 1);
            assert_eq!(
                (b.slide.value, b.reveal.value),
                (0., 0.),
                "the waiting interval advanced new content"
            );
            for frame in 1..=4 {
                let dt = 1. / 120.;
                b.advance(
                    d,
                    deadline + std::time::Duration::from_secs_f32(dt * frame as f32),
                    dt,
                );
                assert!(b.slide.value > 0. && b.slide.value < 1.);
                assert!((b.slide.value - b.reveal.value).abs() < 0.001);
            }
        }
    }
}

/// A viewport with no overflow must not capture a thumb or schedule a fade.
#[test]
fn a_fitting_viewport_has_no_thumb() {
    let mut wheel = Wheel::default();
    let d = Design::default();
    wheel.bump(80., true, d);
    wheel.advance((0., 0.), 0.1, d, Instant::now());
    assert!(wheel.wake_up().is_none());
    assert_eq!(wheel.thumb.value, 0.);
}
