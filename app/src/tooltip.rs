//! The tooltip of what the pointer rests on: a short line, or a few, on a dark
//! ground, by the pointer. It fades in where the pointer stops on an element
//! that has a tooltip, and fades out when the pointer moves again. The pointer
//! has stopped once it stays still for longer than the gaps between its moves,
//! as its own pace measures them. An element with a tooltip blocks the
//! pointer from the elements behind it, so that only the frontmost one tells
//! what it is.

use std::time::{Duration, Instant};

use gpui::{
    Animation, AnimationExt, AnyElement, AnyWindowHandle, App, DispatchPhase, Global, IntoElement,
    MouseExitEvent, MouseMoveEvent, ParentElement, Pixels, Point, SharedString, Styled, Window,
    anchored, canvas, deferred, div, point, px, rgb,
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

/// The tooltips' state: what the pointer rests on, and what shows.
#[derive(Default)]
pub struct Tooltips {
    /// The element under the pointer, if it has a tooltip: its window, and
    /// its text.
    hovered: Option<(AnyWindowHandle, SharedString)>,
    /// The tooltip that shows, while the pointer stays still.
    shown: Option<Shown>,
    /// The tooltip that fades out, after the pointer moved.
    fading: Option<Shown>,
    /// What the pointer did lately, which tells when it stops.
    pace: PointerPace,
    /// Whether a frame's check of the pointer waits to run.
    waiting: bool,
    /// How many tooltips have shown, which numbers the next one.
    count: usize,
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

    /// Returns whether the pointer has stopped at `at`, a frame's check: it has
    /// once it stays still for longer than the longest gap between its moves
    /// since it last stopped, or, until two moves tell a gap, for as long as a
    /// tooltip takes to fade. A slow hand's moves come further apart than the
    /// frames, so a frame without a move does not end a move. Once the pointer
    /// has stopped, its next moves start the count afresh.
    fn has_stopped(&mut self, at: Instant) -> bool {
        let Some(last) = self.last_move else {
            return true;
        };
        let still = at.saturating_duration_since(last);
        let wait = self
            .longest_gap
            .map_or(theme::TOOLTIP_FADE, |gap| gap.min(theme::TOOLTIP_FADE));
        if still <= wait {
            return false;
        }
        *self = PointerPace::default();
        true
    }
}

/// Returns the listener that sets `text` as the tooltip of an element while
/// the pointer rests on it, and clears it when the pointer leaves.
pub fn show_on_hover(
    text: impl Into<SharedString>,
) -> impl Fn(&bool, &mut Window, &mut App) + 'static {
    let text = text.into();
    move |hovered, window, cx| {
        let element = (window.window_handle(), text.clone());
        let tooltips = cx.default_global::<Tooltips>();
        if *hovered {
            tooltips.hovered = Some(element);
        } else if tooltips.hovered.as_ref() == Some(&element) {
            tooltips.hovered = None;
        }
        watch_pointer(window, cx);
    }
}

/// Notes that the pointer moved: the tooltip on screen fades out, and the
/// next frame without a move shows the tooltip under the pointer.
pub fn note_pointer_move(window: &mut Window, cx: &mut App) {
    let tooltips = cx.default_global::<Tooltips>();
    tooltips.pace.note_move(Instant::now());
    if let Some(shown) = tooltips.shown.take() {
        tooltips.fading = Some(shown);
        window.refresh();
    }
    watch_pointer(window, cx);
}

/// Hides every tooltip at once, as when the pointer leaves the window or the
/// view changes under it.
pub fn hide_tooltip(cx: &mut App) {
    let tooltips = cx.default_global::<Tooltips>();
    tooltips.hovered = None;
    tooltips.shown = None;
    tooltips.fading = None;
}

/// Has the next frame check the pointer, unless a check waits already.
fn watch_pointer(window: &mut Window, cx: &mut App) {
    let tooltips = cx.default_global::<Tooltips>();
    if !tooltips.waiting {
        tooltips.waiting = true;
        window.on_next_frame(check_pointer);
    }
}

/// Checks the pointer at a frame: while it moved since the frame before, the
/// next frame checks again; once it stopped, the tooltip under it shows where
/// it stopped.
fn check_pointer(window: &mut Window, cx: &mut App) {
    let tooltips = cx.default_global::<Tooltips>();
    if !tooltips.pace.has_stopped(Instant::now()) {
        window.on_next_frame(check_pointer);
        return;
    }
    tooltips.waiting = false;
    if tooltips.shown.is_none()
        && let Some((hovered_in, text)) = tooltips.hovered.clone()
        && hovered_in == window.window_handle()
    {
        tooltips.count += 1;
        tooltips.shown = Some(Shown {
            window: hovered_in,
            text,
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

/// Returns an element that hears every move of the pointer in its window,
/// and the pointer leaving it, for the tooltips. It listens to the window
/// itself, so the elements that block the pointer cannot hide a move from it.
pub fn render_pointer_watch() -> impl IntoElement {
    canvas(
        |_, _, _| {},
        |_, _, window, _| {
            window.on_mouse_event(|_: &MouseMoveEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble {
                    note_pointer_move(window, cx);
                }
            });
            window.on_mouse_event(|_: &MouseExitEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble {
                    hide_tooltip(cx);
                    window.refresh();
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
    use gpui::AppContext as _;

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
                    !pace.has_stopped(at(frame)),
                    "stopped at {frame} ms, between moves"
                );
            }
        }
        let last = MOVE_GAP_MS * (moves - 1);
        assert!(
            pace.has_stopped(at(last + 2 * MOVE_GAP_MS)),
            "never stopped"
        );
    }
}
