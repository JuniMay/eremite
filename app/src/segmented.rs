//! A segmented control, as a Mac's, for a choice of more than on and off: a
//! gray track that holds a segment for each choice, the chosen one raised
//! on white, the others flat. When the choice moves, the raised ground
//! slides from the old segment to the new one over FADE_IN; a control that
//! just showed stays still. A segment that a first click armed turns red,
//! for a second click.

use std::rc::Rc;

use gpui::{
    Animation, AnimationExt, App, Bounds, BoxShadow, ClickEvent, Context, Div, ElementId, Entity,
    FontWeight, Pixels, SharedString, Window, div, ease_out_quint, point, prelude::*, px, rgb,
    rgba,
};

use crate::motion::lay_over;
use crate::theme;

/// The height of a control's track.
const TRACK_HEIGHT: f32 = 24.0;
/// The room between the track's edge and its segments.
const TRACK_INSET: f32 = 2.0;
/// The radius of the track's corners.
const TRACK_RADIUS: f32 = 7.0;
/// The radius of a segment's corners: the track's, less the room inside
/// it, so that both round about the same centers.
const SEGMENT_RADIUS: f32 = TRACK_RADIUS - TRACK_INSET;
/// The room at a segment's sides, around its label.
const SEGMENT_PAD: f32 = 10.0;
/// The least width of a segment, so that short labels get the same width.
const SEGMENT_LEAST_WIDTH: f32 = 40.0;
/// The track's ground: black at a low alpha.
const TRACK_GROUND: u32 = 0x00000012;
/// The shadow under the raised segment: black at a low alpha.
const RAISED_SHADOW: u32 = 0x00000024;
/// How far the raised segment's shadow blurs.
const RAISED_BLUR: f32 = 2.0;
/// How far the raised segment's shadow drops.
const RAISED_DROP: f32 = 0.5;

/// How a segmented control looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentedLook {
    /// The place of the chosen segment, if one is chosen.
    pub chosen: Option<usize>,
    /// The place of the segment that a first click armed, in red, for a
    /// second click.
    pub armed: Option<usize>,
}

/// The action that a click on a segment takes, with the segment's place, in
/// the view `V` that holds the control.
pub type SegmentPick<V> = Rc<dyn Fn(&mut V, usize, &mut Window, &mut Context<V>)>;

/// What a segmented control keeps between frames while it shows.
struct SegmentedMemory {
    /// The chosen segment in the last frame.
    chosen: Option<usize>,
    /// The segment that the raised ground slides from, after a move.
    from: Option<usize>,
    /// How many times the choice moved while the control showed: each move
    /// slides the ground anew.
    moves: usize,
    /// Where each segment lay in the last frame, in the window.
    places: Vec<Bounds<Pixels>>,
}

/// Returns the segmented control named `key`, in `window`, with a segment for
/// each of `labels`, which looks as `look` says. A click on a segment hands
/// its place to `pick`.
pub fn render_segmented<V: 'static>(
    key: &str,
    labels: &[SharedString],
    look: SegmentedLook,
    pick: SegmentPick<V>,
    (window, cx): (&mut Window, &mut Context<V>),
) -> Div {
    let memory = remember_choice(key, look.chosen, window, cx);
    let (from, moves, places) = memory.update(cx, |memory, _| {
        (memory.from, memory.moves, memory.places.clone())
    });
    // After a move, the raised ground slides between where the last frame
    // laid the two segments; before any move, the chosen segment is raised.
    let slide = match (from, look.chosen) {
        (Some(from), Some(to)) if moves > 0 => places.get(from).zip(places.get(to)),
        _ => None,
    };
    let track = lay_over(TRACK_GROUND, theme::GROUND);
    let shadow = BoxShadow {
        color: rgba(RAISED_SHADOW).into(),
        offset: point(px(0.0), px(RAISED_DROP)),
        blur_radius: px(RAISED_BLUR),
        spread_radius: px(0.0),
    };
    let segments = labels.iter().enumerate().map(|(place, label)| {
        let pick = pick.clone();
        let chosen = look.chosen == Some(place);
        let segment = div()
            .id(ElementId::Name(format!("{key}-{place}").into()))
            .h_full()
            .min_w(px(SEGMENT_LEAST_WIDTH))
            .px(px(SEGMENT_PAD))
            .flex()
            .items_center()
            .justify_center()
            .rounded(px(SEGMENT_RADIUS))
            .text_size(theme::SMALL_TEXT_SIZE)
            .font_weight(FontWeight::MEDIUM)
            .text_color(rgb(if chosen {
                theme::INK
            } else {
                theme::INK_SECONDARY
            }))
            .child(label.clone())
            .on_click(cx.listener(move |view, _: &ClickEvent, window, cx| {
                pick(view, place, window, cx);
            }));
        if look.armed == Some(place) {
            segment
                .bg(rgb(theme::DANGER))
                .text_color(rgb(theme::GROUND))
        } else if chosen && slide.is_none() {
            segment.bg(rgb(theme::GROUND)).shadow(vec![shadow.clone()])
        } else {
            segment.hover(|segment| segment.text_color(rgb(theme::INK)))
        }
    });
    let row_memory = memory.clone();
    let row = div()
        .flex()
        .h_full()
        .on_children_prepainted(move |places, _, cx| {
            row_memory.update(cx, |memory, _| memory.places = places);
        })
        .children(segments);
    let raised = slide.map(|(from, to)| {
        // The places count from the first segment, which starts past the
        // track's room.
        let first = places.first().map_or(from.origin.x, |first| first.origin.x);
        let left = |place: &Bounds<Pixels>| f32::from(place.origin.x - first) + TRACK_INSET;
        let (left_from, left_to) = (left(from), left(to));
        let (width_from, width_to) = (f32::from(from.size.width), f32::from(to.size.width));
        div()
            .absolute()
            .top(px(TRACK_INSET))
            .h(px(TRACK_HEIGHT - 2.0 * TRACK_INSET))
            .rounded(px(SEGMENT_RADIUS))
            .bg(rgb(theme::GROUND))
            .shadow(vec![shadow])
            .with_animation(
                ElementId::Name(format!("{key}-raised-{moves}").into()),
                Animation::new(theme::FADE_IN).with_easing(ease_out_quint()),
                move |raised, share| {
                    raised
                        .left(px(left_from + (left_to - left_from) * share))
                        .w(px(width_from + (width_to - width_from) * share))
                },
            )
            .into_any_element()
    });
    div()
        .relative()
        .flex_none()
        .h(px(TRACK_HEIGHT))
        .p(px(TRACK_INSET))
        .rounded(px(TRACK_RADIUS))
        .bg(rgb(track))
        .children(raised)
        .child(row)
}

/// Returns the memory of the control named `key` in `window`, with `chosen`
/// as its latest choice: a choice that differs from the last frame's counts
/// a move, from the segment chosen before.
fn remember_choice(
    key: &str,
    chosen: Option<usize>,
    window: &mut Window,
    cx: &mut App,
) -> Entity<SegmentedMemory> {
    let memory_id = ElementId::Name(format!("{key}-memory").into());
    let memory = window.use_keyed_state(memory_id, cx, |_, _| SegmentedMemory {
        chosen,
        from: None,
        moves: 0,
        places: Vec::new(),
    });
    memory.update(cx, |memory, _| {
        if memory.chosen != chosen {
            memory.from = memory.chosen;
            memory.chosen = chosen;
            memory.moves += 1;
        }
    });
    memory
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Modifiers, Render, TestAppContext};

    /// How far the tests' control lies from the window's top and left edges.
    const PLACE: f32 = 40.0;
    /// How far into the first segment, past the track's room, a click lands.
    const INTO_FIRST: f32 = 4.0;

    /// A window with a segmented control of three choices, which keeps the
    /// place of the chosen one.
    struct ThreeChoices {
        /// The place of the chosen segment.
        chosen: usize,
    }

    impl Render for ThreeChoices {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let labels = ["one", "two", "three"].map(SharedString::from);
            let look = SegmentedLook {
                chosen: Some(self.chosen),
                armed: None,
            };
            let pick: SegmentPick<ThreeChoices> = Rc::new(|view, place, _, cx| {
                view.chosen = place;
                cx.notify();
            });
            let control = render_segmented("test", &labels, look, pick, (window, cx));
            let placed = div()
                .absolute()
                .top(px(PLACE))
                .left(px(PLACE))
                .child(control);
            div().size_full().child(placed)
        }
    }

    /// A click on a segment chooses it, and the control slides its raised
    /// ground there in the frames after.
    #[gpui::test]
    fn a_click_on_a_segment_chooses_it(cx: &mut TestAppContext) {
        let (view, cx) = cx.add_window_view(|_, _| ThreeChoices { chosen: 2 });
        let first = point(
            px(PLACE + TRACK_INSET + INTO_FIRST),
            px(PLACE + TRACK_HEIGHT / 2.0),
        );
        cx.simulate_click(first, Modifiers::none());
        cx.run_until_parked();
        assert_eq!(view.read_with(cx, |view, _| view.chosen), 0);
    }
}
