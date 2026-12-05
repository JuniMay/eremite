//! The tooltip of what the pointer rests on: a short line, or a few, on a dark
//! ground, by the pointer. It fades in after the pointer stays still on an
//! element with a tooltip for macOS's initial tooltip delay (or the theme's
//! fallback) and longer than recent gaps between moves. It fades out when the
//! pointer moves again, and clears immediately on click, scroll, or window
//! exit. An element with a tooltip blocks the pointer from the elements behind
//! it, so that only the frontmost one tells what it is.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use gpui::{
    Animation, AnimationExt, AnyElement, AnyWindowHandle, App, DispatchPhase, Global, IntoElement,
    MouseDownEvent, MouseExitEvent, MouseMoveEvent, ParentElement, Pixels, Point, ScrollWheelEvent,
    SharedString, Styled, Window, anchored, canvas, deferred, div, point, px, rgb,
};

use crate::motion::fade_in;
use crate::theme;

/// The space between the pointer and its tooltip, to the right and down.
const POINTER_GAP: f32 = 12.0;
/// The space that a tooltip keeps from the window's edges.
const WINDOW_MARGIN: f32 = 8.0;

/// A tooltip on screen: its window, its text and where the pointer stopped.
#[derive(Clone)]
struct Shown {
    /// The window that it shows in: the one that the pointer stopped in.
    window: AnyWindowHandle,
    /// What it says.
    text: SharedString,
    /// Where the pointer stopped.
    at: Point<Pixels>,
    /// Its number among the tooltips shown, which keys its fade.
    number: usize,
}

/// The element under the pointer, if it has a tooltip.
#[derive(Clone, PartialEq, Eq)]
struct Hovered {
    /// The window that holds the element.
    window: AnyWindowHandle,
    /// What its tooltip says.
    text: SharedString,
    /// The pointer-move number in which the pointer entered the element.
    entered_at_move: u64,
}

/// Returns the initial tooltip delay from macOS defaults, or the fallback when
/// unset.
fn default_tooltip_delay() -> Duration {
    /// Cached initial tooltip delay read once from macOS defaults.
    static DELAY: OnceLock<Duration> = OnceLock::new();
    *DELAY.get_or_init(|| crate::appkit::read_tooltip_delay().unwrap_or(theme::TOOLTIP_DELAY))
}

/// The tooltips' state: what the pointer rests on, and what shows.
pub struct Tooltips {
    /// The element under the pointer, if it has a tooltip.
    hovered: Option<Hovered>,
    /// The tooltip that shows, while the pointer stays still.
    shown: Option<Shown>,
    /// The tooltip that fades out, after the pointer moved.
    fading: Option<Shown>,
    /// What the pointer did lately, which tells when it stops.
    pace: PointerPace,
    /// The window waiting for a frame's check of the pointer, if any.
    waiting: Option<AnyWindowHandle>,
    /// How many pointer moves have been seen, separating exits from newer
    /// enters during the same move.
    move_seq: u64,
    /// How many tooltips have shown, which numbers the next one.
    count: usize,
    /// How long the pointer must stay still before a tooltip shows.
    delay: Duration,
}

impl Default for Tooltips {
    fn default() -> Self {
        Self {
            hovered: None,
            shown: None,
            fading: None,
            pace: PointerPace::default(),
            waiting: None,
            move_seq: 0,
            count: 0,
            delay: default_tooltip_delay(),
        }
    }
}

impl Global for Tooltips {}

/// What the pointer did lately, to tell when it stops: when it last moved, and
/// the longest gap between two of its moves since it last stopped.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PointerPace {
    /// When the pointer last moved, since it last stopped.
    last_move: Option<Instant>,
    /// The longest gap between two moves since the pointer last stopped, of
    /// those shorter than a tooltip's fade.
    longest_gap: Option<Duration>,
}

impl PointerPace {
    /// Notes a move of the pointer at `at`.
    fn note_move(&mut self, at: Instant) {
        if let Some(last) = self.last_move {
            let gap = at.saturating_duration_since(last);
            if gap < theme::TOOLTIP_FADE {
                self.longest_gap = Some(self.longest_gap.map_or(gap, |longest| longest.max(gap)));
            }
        }
        self.last_move = Some(at);
    }

    /// Starts the rest timer at `at` when the pointer enters a target.
    fn note_enter(&mut self, at: Instant) {
        self.last_move = Some(at);
    }

    /// Returns whether the pointer has stayed still at `at` for at least
    /// `delay` and longer than the longest gap between recent moves (or a
    /// tooltip's fade until two moves tell a gap). Once the pointer has
    /// stopped, its next moves start the count afresh.
    fn has_stopped(&mut self, at: Instant, delay: Duration) -> bool {
        let Some(last) = self.last_move else {
            return true;
        };
        let still = at.saturating_duration_since(last);
        let pace_wait = self.longest_gap.unwrap_or(theme::TOOLTIP_FADE);
        if still < delay || still <= pace_wait {
            return false;
        }
        *self = PointerPace::default();
        true
    }
}

/// Returns the listener that sets `text` as the tooltip of an element while
/// the pointer rests on it, and clears it when the pointer leaves. Empty text
/// claims no hover.
pub fn show_on_hover(
    text: impl Into<SharedString>,
) -> impl Fn(&bool, &mut Window, &mut App) + 'static {
    let text = text.into();
    move |hovered, window, cx| {
        let handle = window.window_handle();
        let tooltips = cx.default_global::<Tooltips>();
        if *hovered {
            if text.is_empty() {
                return;
            }
            let same = tooltips
                .hovered
                .as_ref()
                .is_some_and(|current| current.window == handle && current.text == text);
            tooltips.hovered = Some(Hovered {
                window: handle,
                text: text.clone(),
                entered_at_move: tooltips.move_seq,
            });
            if !same || tooltips.pace.last_move.is_none() {
                tooltips.pace.note_enter(Instant::now());
            }
            watch_pointer(window, cx);
        } else {
            let should_clear = tooltips.hovered.as_ref().is_some_and(|current| {
                current.window == handle
                    && (current.entered_at_move != tooltips.move_seq
                        || (tooltips.move_seq == 0 && current.text == text))
            });
            if should_clear {
                tooltips.hovered = None;
                if let Some(shown) = tooltips.shown.take_if(|tip| tip.window == handle) {
                    tooltips.fading = Some(shown);
                    window.refresh();
                }
            }
        }
    }
}

/// Notes that the pointer moved: advances the move counter, fades out any
/// shown tooltip, and schedules a stop check only while a target in `window`
/// is hovered.
pub fn note_pointer_move(window: &mut Window, cx: &mut App) {
    let handle = window.window_handle();
    let tooltips = cx.default_global::<Tooltips>();
    tooltips.move_seq = tooltips.move_seq.wrapping_add(1);
    tooltips.pace.note_move(Instant::now());
    if let Some(shown) = tooltips.shown.take() {
        tooltips.fading = Some(shown);
        window.refresh();
    }
    if tooltips
        .hovered
        .as_ref()
        .is_some_and(|hovered| hovered.window == handle)
    {
        watch_pointer(window, cx);
    }
}

/// Hides every tooltip at once, as when the pointer leaves the window or the
/// view changes under it.
pub fn hide_tooltip(cx: &mut App) {
    let tooltips = cx.default_global::<Tooltips>();
    tooltips.hovered = None;
    tooltips.shown = None;
    tooltips.fading = None;
}

/// Clears every tooltip and refreshes `window` only when it was drawing one.
fn dismiss_tooltip(window: &mut Window, cx: &mut App) {
    let handle = window.window_handle();
    let needs_refresh = cx.try_global::<Tooltips>().is_some_and(|tooltips| {
        tooltips
            .shown
            .as_ref()
            .is_some_and(|tip| tip.window == handle)
            || tooltips
                .fading
                .as_ref()
                .is_some_and(|tip| tip.window == handle)
    });
    hide_tooltip(cx);
    if needs_refresh {
        window.refresh();
    }
}

/// Has the next frame check the pointer in `window`, unless it waits already.
fn watch_pointer(window: &mut Window, cx: &mut App) {
    let handle = window.window_handle();
    let tooltips = cx.default_global::<Tooltips>();
    if tooltips.waiting != Some(handle) {
        tooltips.waiting = Some(handle);
        window.on_next_frame(check_pointer);
    }
}

/// Checks the pointer at a frame: stops checking when nothing is hovered in
/// `window`, rechecks while the pointer has not rested long enough, and shows
/// the hovered tooltip once it stops.
fn check_pointer(window: &mut Window, cx: &mut App) {
    let handle = window.window_handle();
    let tooltips = cx.default_global::<Tooltips>();
    let hovered_here = tooltips
        .hovered
        .as_ref()
        .is_some_and(|hovered| hovered.window == handle);
    if !hovered_here {
        if tooltips.waiting == Some(handle) {
            tooltips.waiting = None;
        }
        return;
    }
    let delay = tooltips.delay;
    if !tooltips.pace.has_stopped(Instant::now(), delay) {
        if tooltips.waiting == Some(handle) {
            window.on_next_frame(check_pointer);
        }
        return;
    }
    if tooltips.waiting == Some(handle) {
        tooltips.waiting = None;
    }
    if tooltips.shown.is_none()
        && let Some(hovered) = tooltips.hovered.clone()
        && hovered.window == handle
    {
        tooltips.count += 1;
        tooltips.shown = Some(Shown {
            window: hovered.window,
            text: hovered.text,
            at: window.mouse_position(),
            number: tooltips.count,
        });
        window.refresh();
    }
}

/// Returns the tooltips to draw over everything in `window`: the one that
/// shows, and the one that fades out.
pub fn render_tooltips(window: &Window, cx: &App) -> Vec<AnyElement> {
    let Some(tooltips) = cx.try_global::<Tooltips>() else {
        return Vec::new();
    };
    let here = |tip: &&Shown| tip.window == window.window_handle();
    let mut drawn = Vec::new();
    if let Some(fading) = tooltips.fading.as_ref().filter(here) {
        let tip = render_tip(fading).with_animation(
            ("tooltip-fade", fading.number),
            Animation::new(theme::TOOLTIP_FADE),
            |tip, done| tip.opacity(1.0 - done),
        );
        drawn.push(place_tip(fading.at, tip.into_any_element()));
    }
    if let Some(shown) = tooltips.shown.as_ref().filter(here) {
        let tip = fade_in(render_tip(shown), ("tooltip-show", shown.number));
        drawn.push(place_tip(shown.at, tip));
    }
    drawn
}

/// Returns the look of `tooltip`: its text on a dark ground.
fn render_tip(tooltip: &Shown) -> gpui::Div {
    div()
        .px_2()
        .py_1()
        .rounded_md()
        .bg(rgb(theme::INK))
        .text_color(rgb(theme::GROUND))
        .text_size(theme::SMALL_TEXT_SIZE)
        .whitespace_nowrap()
        .child(tooltip.text.clone())
}

/// Returns `tip` placed by the pointer's stop `at`, inside the window, over
/// everything.
fn place_tip(at: Point<Pixels>, tip: AnyElement) -> AnyElement {
    let placed = anchored()
        .position(at + point(px(POINTER_GAP), px(POINTER_GAP)))
        .snap_to_window_with_margin(px(WINDOW_MARGIN))
        .child(tip);
    deferred(placed).into_any_element()
}

/// Returns an element that hears every pointer move, press, scroll, and exit
/// in its window, for the tooltips. It listens during the capture phase so
/// controls that stop propagation cannot hide events from it.
pub fn render_pointer_watch() -> impl IntoElement {
    canvas(
        |_, _, _| {},
        |_, _, window, _| {
            window.on_mouse_event(|_: &MouseMoveEvent, phase, window, cx| {
                if phase == DispatchPhase::Capture {
                    note_pointer_move(window, cx);
                }
            });
            window.on_mouse_event(|_: &MouseDownEvent, phase, window, cx| {
                if phase == DispatchPhase::Capture {
                    dismiss_tooltip(window, cx);
                }
            });
            window.on_mouse_event(|_: &ScrollWheelEvent, phase, window, cx| {
                if phase == DispatchPhase::Capture {
                    dismiss_tooltip(window, cx);
                }
            });
            window.on_mouse_event(|_: &MouseExitEvent, phase, window, cx| {
                if phase == DispatchPhase::Capture {
                    dismiss_tooltip(window, cx);
                }
            });
        },
    )
    .absolute()
    .size_full()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::prelude::*;

    /// A view with nothing in it, for the tests' windows.
    struct Blank;

    impl gpui::Render for Blank {
        fn render(&mut self, _: &mut Window, _: &mut gpui::Context<Self>) -> impl IntoElement {
            div()
        }
    }

    /// A tooltip shows in the window that the pointer stopped in, and in no
    /// other, such as the Settings window beside the main one.
    #[gpui::test]
    fn a_tooltip_shows_in_its_own_window_alone(cx: &mut gpui::TestAppContext) {
        let first: AnyWindowHandle = cx.add_window(|_, _| Blank).into();
        let second: AnyWindowHandle = cx.add_window(|_, _| Blank).into();
        cx.update(|cx| {
            cx.default_global::<Tooltips>().shown = Some(Shown {
                window: first,
                text: "tip".into(),
                at: Point::default(),
                number: 1,
            });
        });
        let mut count_drawn = |window| {
            let drawn = |_, window: &mut Window, cx: &mut App| render_tooltips(window, cx).len();
            cx.update_window(window, drawn).expect("the window is open")
        };
        assert_eq!(count_drawn(first), 1);
        assert_eq!(count_drawn(second), 0);
    }

    /// The time between two moves of the tests' pointer: three frames of 8 ms,
    /// as a slow hand moves on a display of 120 frames a second.
    const MOVE_GAP_MS: u64 = 24;
    /// The time between two frames of the tests' display.
    const FRAME_MS: u64 = 8;

    /// A pointer that moves slower than the frames come has not stopped at
    /// the frames between its moves, and has once it stays still for longer
    /// than its gaps.
    #[test]
    fn a_pointer_that_moves_slower_than_the_frames_has_not_stopped() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut pace = PointerPace::default();
        let moves = 10;
        for step in 0..moves {
            let moved = MOVE_GAP_MS * step;
            pace.note_move(at(moved));
            for frame in [moved + FRAME_MS, moved + 2 * FRAME_MS] {
                assert!(
                    !pace.has_stopped(at(frame), Duration::ZERO),
                    "stopped at {frame} ms, between moves"
                );
            }
        }
        let last = MOVE_GAP_MS * (moves - 1);
        assert!(
            pace.has_stopped(at(last + 2 * MOVE_GAP_MS), Duration::ZERO),
            "never stopped"
        );
    }

    /// A view holding one hover target that can change its tooltip text or
    /// disappear when clicked, beside the window's pointer watch.
    struct HoverTarget {
        /// The target's tooltip text.
        text: SharedString,
        /// Whether the target stays in the view.
        visible: bool,
        /// Whether clicking the target hides it.
        hide_on_click: bool,
    }

    impl gpui::Render for HoverTarget {
        fn render(&mut self, _: &mut Window, cx: &mut gpui::Context<Self>) -> impl IntoElement {
            let hide_on_click = self.hide_on_click;
            let target = self.visible.then(|| {
                div()
                    .id("hover-target")
                    .w(px(80.0))
                    .h(px(40.0))
                    .on_hover(show_on_hover(self.text.clone()))
                    .on_click(cx.listener(move |view, _: &gpui::ClickEvent, _, cx| {
                        if hide_on_click {
                            view.visible = false;
                            cx.notify();
                        }
                    }))
            });
            div()
                .relative()
                .size_full()
                .children(target)
                .child(render_pointer_watch())
        }
    }

    /// Leaving a hovered element after its tooltip text changed clears hover
    /// instead of leaving the old tooltip stuck across blank space.
    #[gpui::test]
    fn hovered_text_change_clears_on_exit(cx: &mut gpui::TestAppContext) {
        let (view, cx) = cx.add_window_view(|_, _| HoverTarget {
            text: "Serve it: its entry joins the models file".into(),
            visible: true,
            hide_on_click: false,
        });
        cx.simulate_mouse_move(point(px(20.0), px(20.0)), None, gpui::Modifiers::none());
        cx.read(|cx| {
            assert!(
                cx.global::<Tooltips>().hovered.is_some(),
                "pointer entered target"
            );
        });
        view.update(cx, |view, cx| {
            view.text = "Stop serving it: its entry leaves the models file".into();
            cx.notify();
        });
        cx.refresh().ok();
        cx.simulate_mouse_move(point(px(200.0), px(200.0)), None, gpui::Modifiers::none());
        cx.read(|cx| {
            assert!(
                cx.global::<Tooltips>().hovered.is_none(),
                "stale tooltip stayed hovered after leaving target"
            );
        });
    }

    /// Clicking a hovered element that unmounts clears hover immediately.
    #[gpui::test]
    fn click_clears_hovered_tooltip_before_unmount(cx: &mut gpui::TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| HoverTarget {
            text: "Reset this setting".into(),
            visible: true,
            hide_on_click: true,
        });
        let inside = point(px(20.0), px(20.0));
        cx.simulate_mouse_move(inside, None, gpui::Modifiers::none());
        cx.read(|cx| {
            assert!(
                cx.global::<Tooltips>().hovered.is_some(),
                "pointer entered target"
            );
        });
        cx.simulate_click(inside, gpui::Modifiers::none());
        cx.refresh().ok();
        cx.simulate_mouse_move(point(px(200.0), px(200.0)), None, gpui::Modifiers::none());
        cx.read(|cx| {
            assert!(
                cx.global::<Tooltips>().hovered.is_none(),
                "unmounted target left its tooltip hovered"
            );
        });
    }

    /// Scrolling clears both hovered and shown tooltips immediately.
    #[gpui::test]
    fn scroll_clears_hovered_and_shown_tooltip(cx: &mut gpui::TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| HoverTarget {
            text: "tip".into(),
            visible: true,
            hide_on_click: false,
        });
        let handle = cx.window_handle();
        let inside = point(px(20.0), px(20.0));
        cx.simulate_mouse_move(inside, None, gpui::Modifiers::none());
        cx.update(|_, cx| {
            cx.default_global::<Tooltips>().shown = Some(Shown {
                window: handle,
                text: "tip".into(),
                at: inside,
                number: 1,
            });
        });
        cx.simulate_event(gpui::ScrollWheelEvent {
            position: inside,
            delta: gpui::ScrollDelta::Pixels(point(px(0.0), px(-12.0))),
            ..Default::default()
        });
        cx.read(|cx| {
            let tooltips = cx.global::<Tooltips>();
            assert!(tooltips.hovered.is_none(), "scroll left tooltip hovered");
            assert!(tooltips.shown.is_none(), "scroll left tooltip shown");
        });
    }

    /// An element with empty tooltip text does not claim hover.
    #[gpui::test]
    fn empty_tooltip_text_does_not_hover(cx: &mut gpui::TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| HoverTarget {
            text: "".into(),
            visible: true,
            hide_on_click: false,
        });
        cx.simulate_mouse_move(point(px(20.0), px(20.0)), None, gpui::Modifiers::none());
        cx.read(|cx| {
            assert!(
                cx.try_global::<Tooltips>()
                    .is_none_or(|tooltips| tooltips.hovered.is_none()),
                "empty tooltip claimed hover"
            );
        });
    }

    /// Two adjacent hover targets beside the window's pointer watch.
    struct TwoTargets {
        /// The first target's tooltip text.
        first: SharedString,
        /// The second target's tooltip text.
        second: SharedString,
    }

    impl gpui::Render for TwoTargets {
        fn render(&mut self, _: &mut Window, _: &mut gpui::Context<Self>) -> impl IntoElement {
            div()
                .relative()
                .size_full()
                .flex()
                .child(
                    div()
                        .id("first-target")
                        .w(px(80.0))
                        .h(px(40.0))
                        .on_hover(show_on_hover(self.first.clone())),
                )
                .child(
                    div()
                        .id("second-target")
                        .w(px(80.0))
                        .h(px(40.0))
                        .on_hover(show_on_hover(self.second.clone())),
                )
                .child(render_pointer_watch())
        }
    }

    /// Moving directly from one target to an adjacent target keeps the new
    /// target hovered, even when both share the same tooltip text.
    #[gpui::test]
    fn moving_between_targets_keeps_new_hover(cx: &mut gpui::TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| TwoTargets {
            first: "Reset".into(),
            second: "Reset".into(),
        });
        cx.simulate_mouse_move(point(px(20.0), px(20.0)), None, gpui::Modifiers::none());
        cx.simulate_mouse_move(point(px(100.0), px(20.0)), None, gpui::Modifiers::none());
        cx.read(|cx| {
            assert!(
                cx.global::<Tooltips>().hovered.is_some(),
                "moving onto the second target cleared its hover"
            );
        });
    }

    /// Brief pauses after fast pointer moves do not count as stopped before
    /// the fallback tooltip delay has elapsed.
    #[test]
    fn short_pause_after_fast_moves_does_not_stop_pointer() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut pace = PointerPace::default();
        for step in 0..5 {
            pace.note_move(at(step * FRAME_MS));
        }
        let last = 4 * FRAME_MS;
        for pause in [2 * FRAME_MS, 150, 600] {
            assert!(
                !pace.has_stopped(at(last + pause), theme::TOOLTIP_DELAY),
                "stopped too soon after {pause} ms"
            );
        }
        assert!(
            pace.has_stopped(at(last + 700), theme::TOOLTIP_DELAY),
            "did not stop after 700 ms"
        );
    }

    /// Moving the pointer across blank space does not schedule a frame check.
    #[gpui::test]
    fn moving_over_blank_space_does_not_schedule_check(cx: &mut gpui::TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| HoverTarget {
            text: "tip".into(),
            visible: true,
            hide_on_click: false,
        });
        cx.simulate_mouse_move(point(px(200.0), px(200.0)), None, gpui::Modifiers::none());
        cx.read(|cx| {
            let tooltips = cx.global::<Tooltips>();
            assert!(tooltips.hovered.is_none());
            assert!(tooltips.waiting.is_none());
        });
    }
}
