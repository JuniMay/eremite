//! The scroll bar of a part that scrolls up and down: a round thumb in a
//! gutter at the part's right edge, as long as the share of the content that
//! shows, at the place of what shows. It shows while the content is taller
//! than the part. Dragging the thumb scrolls the part. A press on the gutter
//! beside the thumb moves the thumb's middle there, and the drag goes on from
//! there. While the pointer is on the gutter or drags the thumb, the thumb is
//! wider and darker, on a light track. The wheel scrolls the part as before.
//!
//! The gutter is the part's right padding, so the thumb never lies over the
//! content. A part whose parent leaves a margin at its right reaches into
//! that margin with its padding, so its content stays where it was. The bar
//! is a child of the part, or of a box around a list, that takes no room: it
//! draws at the part's bounds, as the part's scroll tells them.

use std::collections::HashMap;

use gpui::{
    App, Bounds, DispatchPhase, Global, IntoElement, ListState, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, Pixels, ScrollHandle, SharedString, Styled, Window, canvas, fill,
    point, px, rgba, size,
};

use crate::theme;

/// The gutter of a part whose parent leaves it no margin to reach into: room
/// for the held thumb with a few points on each side.
pub const BAR_GUTTER: Pixels = px(12.0);
/// The width of the thumb while the pointer is away: thin, as macOS's own.
const THUMB_WIDTH: f32 = 6.0;
/// The width of the thumb while the pointer is on the gutter or drags it.
const HELD_THUMB_WIDTH: f32 = 8.0;
/// The space between the thumb and the part's top and bottom.
const THUMB_INSET: f32 = 2.0;
/// The shortest thumb, so that the thumb of a long content stays easy to
/// grab.
const THUMB_LEAST_LENGTH: f32 = 24.0;

/// What a scroll bar scrolls.
#[derive(Clone)]
pub enum Scrolled {
    /// A part that scrolls with its scroll handle.
    Handle(ScrollHandle),
    /// A list that draws only its rows on the screen, with its state.
    List(ListState),
}

impl From<&ScrollHandle> for Scrolled {
    fn from(handle: &ScrollHandle) -> Scrolled {
        Scrolled::Handle(handle.clone())
    }
}

impl From<&ListState> for Scrolled {
    fn from(list: &ListState) -> Scrolled {
        Scrolled::List(list.clone())
    }
}

impl Scrolled {
    /// Returns the part's bounds in the window.
    fn find_bounds(&self) -> Bounds<Pixels> {
        match self {
            Scrolled::Handle(handle) => handle.bounds(),
            Scrolled::List(list) => list.viewport_bounds(),
        }
    }

    /// Returns how far the part's content scrolls at most.
    fn find_most(&self) -> Pixels {
        match self {
            Scrolled::Handle(handle) => handle.max_offset().height,
            Scrolled::List(list) => list.max_offset_for_scrollbar().height,
        }
    }

    /// Returns how far down the part's content has scrolled.
    fn find_scrolled(&self) -> Pixels {
        match self {
            Scrolled::Handle(handle) => -handle.offset().y,
            Scrolled::List(list) => -list.scroll_px_offset_for_scrollbar().y,
        }
    }

    /// Scrolls the part's content `down` from its top.
    fn scroll_to(&self, down: Pixels) {
        match self {
            Scrolled::Handle(handle) => handle.set_offset(point(handle.offset().x, -down)),
            Scrolled::List(list) => list.set_offset_from_scrollbar(point(px(0.0), -down)),
        }
    }

    /// Tells a list that a drag of its thumb starts, when `starts`, or ends,
    /// so that the rows that it measures meanwhile do not move the thumb.
    fn tell_drag(&self, starts: bool) {
        match (self, starts) {
            (Scrolled::List(list), true) => list.scrollbar_drag_started(),
            (Scrolled::List(list), false) => list.scrollbar_drag_ended(),
            (Scrolled::Handle(_), _) => {}
        }
    }
}

/// What a scroll bar keeps between frames.
#[derive(Default)]
struct BarState {
    /// The scroll handle of a part that keeps none of its own.
    handle: ScrollHandle,
    /// While the pointer drags the thumb, where it holds the thumb: the
    /// distance from the thumb's top. None while no drag runs.
    grab: Option<Pixels>,
    /// Whether the pointer is on the gutter.
    is_hovered: bool,
}

/// The scroll bars' states, each by the name of its part.
#[derive(Default)]
struct ScrollBars(HashMap<SharedString, BarState>);

impl Global for ScrollBars {}

/// Returns the state of the scroll bar named `key`, made at its first use.
fn find_state<'a>(key: &SharedString, cx: &'a mut App) -> &'a mut BarState {
    cx.default_global::<ScrollBars>()
        .0
        .entry(key.clone())
        .or_default()
}

/// Returns the scroll handle that the part named `key` keeps between frames.
/// A part that keeps no handle of its own tracks its scroll with it.
pub fn keep_scroll_handle(key: impl Into<SharedString>, cx: &mut App) -> ScrollHandle {
    find_state(&key.into(), cx).handle.clone()
}

/// The places of a scroll bar's parts in the window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BarLayout {
    /// The gutter: the strip at the part's right edge that takes the pointer.
    gutter: Bounds<Pixels>,
    /// The track: where the thumb's top and bottom can go.
    track: Bounds<Pixels>,
    /// The thumb.
    thumb: Bounds<Pixels>,
    /// How far the part's content scrolls at most.
    most: Pixels,
}

impl BarLayout {
    /// Returns how far down the part's content goes for a thumb whose top
    /// lies at `top`, kept within the track.
    fn find_scroll(&self, top: Pixels) -> Pixels {
        let travel = self.track.size.height - self.thumb.size.height;
        if travel <= px(0.0) {
            return px(0.0);
        }
        self.most * ((top - self.track.top()) / travel).clamp(0.0, 1.0)
    }
}

/// Lays out the scroll bar of `scrolled`, in a gutter `gutter` wide at its
/// right edge, with the thumb `width` wide in the gutter's middle. Returns
/// None while the content fits.
fn lay_out_bar(scrolled: &Scrolled, gutter: Pixels, width: f32) -> Option<BarLayout> {
    let part = scrolled.find_bounds();
    let most = scrolled.find_most();
    if most <= px(0.0) || part.size.height <= px(0.0) {
        return None;
    }
    let gutter = Bounds::new(
        point(part.right() - gutter, part.top()),
        size(gutter, part.size.height),
    );
    let track = Bounds::new(
        point(
            gutter.center().x - px(width / 2.0),
            part.top() + px(THUMB_INSET),
        ),
        size(
            px(width),
            (part.size.height - px(2.0 * THUMB_INSET)).max(px(0.0)),
        ),
    );
    let content = part.size.height + most;
    let length = (track.size.height * (part.size.height / content))
        .max(px(THUMB_LEAST_LENGTH))
        .min(track.size.height);
    let scrolled = scrolled.find_scrolled().clamp(px(0.0), most);
    let top = track.top() + (track.size.height - length) * (scrolled / most);
    let thumb = Bounds::new(point(track.left(), top), size(px(width), length));
    Some(BarLayout {
        gutter,
        track,
        thumb,
        most,
    })
}

/// Returns the scroll bar named `key` of `scrolled`, in the gutter `gutter`
/// wide at its right edge, which the part keeps as its right padding. It
/// takes no room. It goes last among the part's children, or after a list in
/// a box that does not scroll, so that it draws over the part.
pub fn render_scroll_bar(
    key: impl Into<SharedString>,
    scrolled: impl Into<Scrolled>,
    gutter: Pixels,
) -> impl IntoElement {
    let (key, scrolled) = (key.into(), scrolled.into());
    // Out of the flow, with no size, where the content starts, so that it
    // adds nothing to the content that the part measures: pinned to the
    // part's corner, it would add the part's padding.
    canvas(
        |_, _, _| (),
        move |_, _, window, cx| paint_scroll_bar(key, &scrolled, gutter, window, cx),
    )
    .absolute()
    .size_0()
}

/// Paints the scroll bar named `key` of `scrolled`, in the gutter `gutter`
/// wide at its right edge, and listens to the pointer on it until the next
/// frame.
fn paint_scroll_bar(
    key: SharedString,
    scrolled: &Scrolled,
    gutter: Pixels,
    window: &mut Window,
    cx: &mut App,
) {
    let state = find_state(&key, cx);
    let is_held = state.is_hovered || state.grab.is_some();
    let width = if is_held {
        HELD_THUMB_WIDTH
    } else {
        THUMB_WIDTH
    };
    let Some(layout) = lay_out_bar(scrolled, gutter, width) else {
        return;
    };
    let radius = px(width / 2.0);
    if is_held {
        window.paint_quad(fill(layout.track, rgba(theme::TRACK)).corner_radii(radius));
    }
    let color = if is_held {
        theme::SCROLL_THUMB_HELD
    } else {
        theme::SCROLL_THUMB
    };
    window.paint_quad(fill(layout.thumb, rgba(color)).corner_radii(radius));

    // A press on the gutter grabs the thumb: where it was pressed, or, beside
    // the thumb, at the thumb's middle, which moves there at once.
    let (pressed, pressed_key) = (scrolled.clone(), key.clone());
    window.on_mouse_event(move |event: &MouseDownEvent, phase, window, cx| {
        if phase != DispatchPhase::Bubble
            || event.button != MouseButton::Left
            || !layout.gutter.contains(&event.position)
        {
            return;
        }
        let thumb = layout.thumb;
        let grab = if thumb.contains(&event.position) {
            event.position.y - thumb.top()
        } else {
            let middle = thumb.size.height / 2.0;
            pressed.scroll_to(layout.find_scroll(event.position.y - middle));
            middle
        };
        pressed.tell_drag(true);
        find_state(&pressed_key, cx).grab = Some(grab);
        cx.stop_propagation();
        window.refresh();
    });
    // A move drags the thumb that the pointer holds, and tells whether the
    // pointer is on the gutter.
    let (moved, moved_key) = (scrolled.clone(), key.clone());
    window.on_mouse_event(move |event: &MouseMoveEvent, phase, window, cx| {
        if phase != DispatchPhase::Bubble {
            return;
        }
        let is_hovered = layout.gutter.contains(&event.position);
        let state = find_state(&moved_key, cx);
        let mut is_changed = state.is_hovered != is_hovered;
        state.is_hovered = is_hovered;
        match (state.grab, event.pressed_button) {
            (Some(grab), Some(MouseButton::Left)) => {
                moved.scroll_to(layout.find_scroll(event.position.y - grab));
                is_changed = true;
            }
            (Some(_), _) => {
                state.grab = None;
                moved.tell_drag(false);
                is_changed = true;
            }
            (None, _) => {}
        }
        if is_changed {
            window.refresh();
        }
    });
    // Letting go ends the drag.
    let released = scrolled.clone();
    window.on_mouse_event(move |event: &MouseUpEvent, phase, window, cx| {
        if phase != DispatchPhase::Bubble || event.button != MouseButton::Left {
            return;
        }
        if find_state(&key, cx).grab.take().is_some() {
            released.tell_drag(false);
            window.refresh();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        Context, InteractiveElement, Modifiers, ParentElement, Render, StatefulInteractiveElement,
        TestAppContext, div, prelude::FluentBuilder,
    };

    /// The height of the tests' part.
    const PART_HEIGHT: f32 = 200.0;
    /// The height of the tests' content: five times the part's.
    const CONTENT_HEIGHT: f32 = 1000.0;
    /// The width of the tests' part.
    const PART_WIDTH: f32 = 300.0;
    /// The padding of the tests' part, which holds the gutter on the right.
    const PART_PAD: f32 = 20.0;

    /// A part with `.0` points of content, padded as the Settings window's
    /// pages, with a scroll bar in its right padding. With `.1`, the part is
    /// a column of flex boxes, as most of the app's parts are.
    struct Part(f32, bool);

    impl Render for Part {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let handle = keep_scroll_handle("part", cx);
            div()
                .id("part")
                .w(px(PART_WIDTH))
                .h(px(PART_HEIGHT))
                .p(px(PART_PAD))
                .overflow_y_scroll()
                .track_scroll(&handle)
                .when(self.1, |part| part.flex().flex_col().gap_2())
                .child(
                    div()
                        .debug_selector(|| "content".into())
                        .flex_none()
                        .h(px(self.0)),
                )
                .child(render_scroll_bar("part", &handle, px(PART_PAD)))
        }
    }

    /// Returns the tests' part's scroll handle.
    fn find_handle(cx: &mut gpui::VisualTestContext) -> ScrollHandle {
        cx.update(|_, cx| keep_scroll_handle("part", cx))
    }

    /// A press on the track beside the thumb moves the thumb's middle there,
    /// dragging the thumb scrolls the part along, and the part scrolls no
    /// further than its content. The thumb lies in the gutter, clear of the
    /// content.
    #[gpui::test]
    fn the_thumb_jumps_where_the_track_is_pressed_and_follows_a_drag(cx: &mut TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| Part(CONTENT_HEIGHT, true));
        cx.run_until_parked();
        let handle = find_handle(cx);
        let scrolled = Scrolled::from(&handle);
        let layout = lay_out_bar(&scrolled, px(PART_PAD), THUMB_WIDTH).expect("it overflows");
        let content = cx.debug_bounds("content").expect("the content showed");
        assert!(
            layout.thumb.left() >= content.right(),
            "the thumb is over the content"
        );
        let x = layout.gutter.center().x;
        // The track's middle: the part's middle shows.
        let middle = point(x, layout.track.center().y);
        cx.simulate_mouse_down(middle, MouseButton::Left, Modifiers::none());
        let most = f32::from(layout.most);
        let down = -f32::from(handle.offset().y);
        assert!((down - most / 2.0).abs() < 1.0, "scrolled {down} of {most}");
        // A drag to below the track's end scrolls to the content's end.
        let below = point(x, layout.track.bottom() + px(50.0));
        cx.simulate_mouse_move(below, MouseButton::Left, Modifiers::none());
        assert_eq!(handle.offset().y, -layout.most);
        cx.simulate_mouse_up(below, MouseButton::Left, Modifiers::none());
        // After the drag, a move leaves the part where it is.
        let above = point(x, layout.track.top());
        cx.simulate_mouse_move(above, None, Modifiers::none());
        assert_eq!(handle.offset().y, -layout.most);
    }

    /// A padded part whose content fits does not scroll, and has no bar: the
    /// bar takes no room of its own, in a plain box or in a column.
    #[gpui::test]
    fn content_that_fits_has_no_bar(cx: &mut TestAppContext) {
        let fits = PART_HEIGHT - 2.0 * PART_PAD;
        for is_column in [false, true] {
            let (_, cx) = cx.add_window_view(|_, _| Part(fits, is_column));
            cx.run_until_parked();
            let handle = find_handle(cx);
            assert_eq!(handle.max_offset().height, px(0.0), "column {is_column}");
            let scrolled = Scrolled::from(&handle);
            assert!(lay_out_bar(&scrolled, px(PART_PAD), THUMB_WIDTH).is_none());
        }
    }
}
