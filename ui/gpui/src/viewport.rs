//! Independent scroll regions and resizable neighboring panes.
use crate::{Design, Rect, navigation::Wheel, place};
use gpui::{Context, Div, MouseButton, MouseDownEvent, ScrollEvent, prelude::*, px, rgb};
use std::time::Instant;

/// Visual boundary of a vertical viewport with content behind its header.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScrollEdge {
    /// Dissolve moving content into the stationary background.
    #[default]
    #[serde(alias = "shadow")]
    Fade,
    /// Draw a single physical pixel.
    Line,
}
impl ScrollEdge {
    /// Scroll-edge choices in display order.
    pub const ALL: [Self; 2] = [Self::Fade, Self::Line];
    /// Overlay the content without intercepting wheel or pointer input.
    pub fn paint(self, [x, y, w, depth]: Rect, paper: u32, rule: u32, scale: f32) -> Div {
        use gpui::{linear_color_stop, linear_gradient, rgba};
        match self {
            Self::Line => place(x, y, w, 1. / scale).bg(rgb(rule)),
            Self::Fade => place(x, y, w, depth).bg(linear_gradient(
                180.,
                linear_color_stop(rgb(paper), 0.),
                linear_color_stop(rgba(paper << 8), 1.),
            )),
        }
    }
}
/// Horizontal drag captured anywhere inside a divider.
#[derive(Clone, Copy, Debug)]
pub struct Divider {
    /// Distance from the pointer to the moving boundary at capture time.
    offset: f32,
}
impl Divider {
    /// Preserve the original grab point when dragging outside the handle.
    pub fn grab(pointer: f32, boundary: f32) -> Self {
        Self {
            offset: boundary - pointer,
        }
    }
    /// Current boundary in the same coordinate system used at capture time.
    pub fn at(self, pointer: f32) -> f32 {
        pointer + self.offset
    }
    /// Resolve a split while keeping enough space for each pane. Compress both
    /// minimums proportionally if their sum exceeds the available space.
    pub fn split(available: f32, desired: f32, start: f32, end: f32) -> f32 {
        let available = available.max(0.);
        let (start, end) = (start.max(0.), end.max(0.));
        if start + end > available {
            return available * start / (start + end);
        }
        desired.clamp(start, (available - end).max(start))
    }
    /// Column resize handle. The parent tracks mouse movement until release.
    pub fn handle<V: 'static>(
        bounds: Rect,
        label: &'static str,
        begin: impl Fn(&mut V, f32) + 'static,
        cx: &Context<V>,
    ) -> impl IntoElement {
        let [x, y, w, h] = bounds;
        place(x, y, w, h)
            .id(label)
            .aria_label(label)
            .cursor(gpui::CursorStyle::ResizeColumn)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |view, e: &MouseDownEvent, _, cx| {
                    begin(view, e.position.x.as_f32());
                    cx.stop_propagation();
                    cx.notify()
                }),
            )
    }
}

/// Shared contrast for thumbs over cards, lists and text.
pub const THUMB_OPACITY: f32 = 0.7;
/// Include three grip widths inside the page and one beyond the far edge.
const INNER_REACH: f32 = 3.;
/// Extra reach for approaching from outside a panel.
const OUTER_REACH: f32 = 1.;
/// Observe a strip around a vertical track, leaving row presses and wheel events alone.
/// Mount this only for a scrollable view, immediately before its draggable thumb.
pub fn edge<V: 'static>(
    track: Rect,
    scroll: impl Fn(&mut V) -> &mut Wheel + 'static,
    cx: &Context<V>,
) -> impl IntoElement {
    let [x, y, width, h] = track;
    // A narrow grip can be hard to approach. Let its sensing area extend
    // three grip widths inward and one outward, clipped by the viewport.
    place(
        x - INNER_REACH * width,
        y,
        (INNER_REACH + 1. + OUTER_REACH) * width,
        h,
    )
    .id("scroll-edge")
    .on_hover(cx.listener(move |view, inside: &bool, _, cx| {
        scroll(view).set_nearby(*inside);
        cx.notify();
    }))
}

/// Scrollable content with a fixed outer viewport and its own wheel.
#[derive(Default)]
pub struct Pane {
    /// Scroll position, motion and indicator timing.
    pub scroll: Wheel,
    /// Last usable height.
    height: f32,
}
impl Pane {
    /// Constrain the current offset immediately when a list contracts.
    pub fn layout(&mut self, height: f32, content: f32) {
        self.height = height.max(0.);
        let max = (content - self.height).max(0.);
        self.scroll.max = max;
        if self.scroll.position() > max {
            self.scroll.axis = crate::motion::Spring::at(max);
        }
    }
    /// Animate this viewport independently of adjacent regions.
    pub fn advance(&mut self, dt: f32, d: Design, now: Instant) -> bool {
        self.scroll.advance((0., self.scroll.max), dt, d, now)
    }
    /// Painting and dragging use identical thumb and travel measurements.
    fn thumb(&self, d: Design) -> (f32, f32) {
        let h = self.height;
        let length = if self.scroll.max == 0. {
            h
        } else {
            (h * h / (h + self.scroll.max)).max(d.row()).min(h)
        };
        (h - length, length)
    }
    /// The indicator has no hit target while hidden.
    pub fn render<V: 'static>(
        &self,
        rect: Rect,
        id: &'static str,
        d: Design,
        content: Div,
        pane: fn(&mut V) -> &mut Self,
        cx: &Context<V>,
    ) -> Div {
        let [x, y, w, h] = rect;
        let offset = self.scroll.position();
        let mut body = place(0., 0., w, h)
            .id(id)
            .overflow_hidden()
            .child(place(0., -offset, w, h + self.scroll.max).child(content))
            .on_scroll(cx.listener(move |view, e: &ScrollEvent, _, cx| {
                let delta = e.delta.pixel_delta(px(d.row()));
                pane(view).scroll.bump(
                    -delta.y.as_f32(),
                    matches!(e.delta, gpui::ScrollDelta::Pixels(_)),
                    d,
                );
                cx.stop_propagation();
                cx.notify()
            }));
        let thickness = d.inset().max(1.);
        if self.scroll.max > 0. {
            body = body.child(edge(
                [w - thickness, 0., thickness, h],
                move |v| &mut pane(v).scroll,
                cx,
            ));
        }
        let opacity = self.scroll.indicator();
        if opacity > 0. {
            let (travel, thumb) = self.thumb(d);
            let top = travel * offset / self.scroll.max;
            body = body.child(
                place(w - thickness, top, thickness, thumb)
                    .rounded_full()
                    .bg(rgb(d.muted()))
                    .opacity(opacity * THUMB_OPACITY)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |view, e: &MouseDownEvent, _, cx| {
                            pane(view).scroll.drag = Some(e.position.y.as_f32() - top);
                            cx.stop_propagation();
                            cx.notify()
                        }),
                    ),
            );
        }
        place(x, y, w, h).child(body)
    }
    /// Move a captured grip, even if the pointer has left the viewport.
    pub fn drag(&mut self, y: f32, d: Design) -> bool {
        let Some(grab) = self.scroll.drag else {
            return false;
        };
        let range = self.scroll.max;
        let (travel, _) = self.thumb(d);
        if travel > 0. {
            self.scroll.axis =
                crate::motion::Spring::at(((y - grab) / travel).clamp(0., 1.) * range);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Resizing preserves the grab offset and does not starve either pane.
    #[test]
    fn split_fits_even_when_minimums_overlap() {
        let drag = Divider::grab(204., 200.);
        assert_eq!(drag.at(324.), 320.);
        assert_eq!(Divider::split(600., drag.at(324.), 100., 300.), 300.);
        assert_eq!(Divider::split(200., -20., 100., 300.), 50.);
    }
    /// Scrolling one pane never advances its neighbor or leaves a thumb after the fade.
    #[test]
    fn adjacent_panes_scroll_independently() {
        let mut a = Pane::default();
        let mut b = Pane::default();
        let mut d = Design::default();
        d.reduced = true;
        a.layout(120., 400.);
        b.layout(120., 300.);
        a.scroll.bump(200., true, d);
        a.advance(1., d, Instant::now());
        assert_eq!(a.scroll.position(), 200.);
        assert_eq!(a.scroll.indicator(), 1.);
        assert_eq!(b.scroll.position(), 0.);
        a.advance(1., d, a.scroll.wake_up().unwrap());
        assert_eq!(a.scroll.indicator(), 0.);
        a.layout(120., 100.);
        assert_eq!(a.scroll.position(), 0.);
    }
}

/// Dragging keeps a grip visible even after the pointer leaves the sensing strip.
#[test]
fn nearby_grip_stays_available_only_while_needed() {
    let mut wheel = Wheel::default();
    let mut d = Design::default();
    d.reduced = true;
    let now = Instant::now();
    wheel.advance((0., 120.), 0., d, now);
    wheel.set_nearby(true);
    assert!(!wheel.advance((0., 120.), 0., d, now));
    assert_eq!(wheel.indicator(), 1.);
    assert_eq!(wheel.position(), 0.);
    assert!(wheel.wake_up().is_none());
    wheel.drag = Some(2.);
    wheel.set_nearby(false);
    wheel.advance((0., 120.), 0., d, now);
    assert_eq!(wheel.indicator(), 1.);
    wheel.drag = None;
    wheel.advance((0., 120.), 0., d, now);
    assert_eq!(wheel.indicator(), 0.);
    wheel.set_nearby(true);
    wheel.advance((0., 0.), 0., d, now);
    assert_eq!(wheel.indicator(), 0.);
}
