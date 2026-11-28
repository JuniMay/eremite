//! A switch, for a setting that is on or off: a round track, in the accent
//! while it is on and in red while a first click arms it, with a white knob
//! at the track's end. When the switch moves, its knob slides and its track
//! takes its new color over FADE_IN; a switch that just showed stays still.

use gpui::{
    Animation, AnimationExt, AnyElement, App, Div, ElementId, Stateful, Styled, Window, div,
    ease_out_quint, prelude::*, px, rgb,
};

use crate::motion::lay_over;
use crate::theme;

/// The width of a switch's track.
const SWITCH_WIDTH: f32 = 34.0;
/// The height of a switch's track.
const SWITCH_HEIGHT: f32 = 20.0;
/// The size of a switch's knob.
const KNOB_SIZE: f32 = 16.0;
/// The space between a switch's knob and its track's end.
const KNOB_INSET: f32 = 2.0;
/// The track of a switch that is off: black at a low alpha.
const OFF_TRACK: u32 = 0x00000026;

/// How a switch looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwitchLook {
    /// Whether it is on.
    pub on: bool,
    /// Whether a first click armed it, in red, for a second click.
    pub armed: bool,
}

/// What a switch keeps between frames while it shows.
struct SwitchMemory {
    /// Whether it was on in the last frame.
    on: bool,
    /// How many times it moved while it showed: each move slides it anew.
    moves: usize,
}

/// Returns the switch named `key`, which looks as `look` says, in `window`.
/// The caller gives it its click and its tooltip.
pub fn render_switch(
    key: &str,
    look: SwitchLook,
    window: &mut Window,
    cx: &mut App,
) -> Stateful<Div> {
    let memory_id = ElementId::Name(format!("{key}-memory").into());
    let memory = window.use_keyed_state(memory_id, cx, |_, _| SwitchMemory {
        on: look.on,
        moves: 0,
    });
    let moves = memory.update(cx, |memory, _| {
        if memory.on != look.on {
            memory.on = look.on;
            memory.moves += 1;
        }
        memory.moves
    });
    // The tracks as opaque colors, which a move mixes.
    let off = lay_over(OFF_TRACK, theme::GROUND);
    let track = match (look.armed, look.on) {
        (true, _) => theme::DANGER,
        (false, true) => theme::ACCENT,
        (false, false) => off,
    };
    let earlier = if look.on { off } else { theme::ACCENT };
    let ends = (KNOB_INSET, SWITCH_WIDTH - KNOB_INSET - KNOB_SIZE);
    let (start, end) = if look.on { ends } else { (ends.1, ends.0) };
    let fill = div().absolute().size_full().rounded_full();
    let knob = div()
        .absolute()
        .top(px(KNOB_INSET))
        .size(px(KNOB_SIZE))
        .rounded_full()
        .bg(rgb(theme::GROUND))
        .shadow_sm();
    let animation = || Animation::new(theme::FADE_IN).with_easing(ease_out_quint());
    let (fill, knob): (AnyElement, AnyElement) = if moves > 0 {
        (
            fill.with_animation(
                ElementId::Name(format!("{key}-fill-{moves}").into()),
                animation(),
                move |fill, share| fill.bg(rgb(theme::mix_colors(track, earlier, share))),
            )
            .into_any_element(),
            knob.with_animation(
                ElementId::Name(format!("{key}-knob-{moves}").into()),
                animation(),
                move |knob, share| knob.left(px(start + (end - start) * share)),
            )
            .into_any_element(),
        )
    } else {
        (
            fill.bg(rgb(track)).into_any_element(),
            knob.left(px(end)).into_any_element(),
        )
    };
    div()
        .id(ElementId::Name(key.to_string().into()))
        .relative()
        .flex_none()
        .w(px(SWITCH_WIDTH))
        .h(px(SWITCH_HEIGHT))
        .child(fill)
        .child(knob)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{ClickEvent, Context, Modifiers, Render, TestAppContext, point};

    /// How far the tests' switch lies from the window's top and left edges.
    const PLACE: f32 = 40.0;

    /// A window with one switch, which keeps whether it is on.
    struct OneSwitch {
        /// Whether the switch is on.
        on: bool,
    }

    impl Render for OneSwitch {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let look = SwitchLook {
                on: self.on,
                armed: false,
            };
            let switch = render_switch("test", look, window, cx).on_click(cx.listener(
                |view, _: &ClickEvent, _, cx| {
                    view.on = !view.on;
                    cx.notify();
                },
            ));
            let placed = div()
                .absolute()
                .top(px(PLACE))
                .left(px(PLACE))
                .child(switch);
            div().size_full().child(placed)
        }
    }

    /// A click turns the switch on, and a second one off, the knob sliding
    /// in the frames after each.
    #[gpui::test]
    fn a_click_moves_the_switch(cx: &mut TestAppContext) {
        let (view, cx) = cx.add_window_view(|_, _| OneSwitch { on: false });
        let middle = point(
            px(PLACE + SWITCH_WIDTH / 2.0),
            px(PLACE + SWITCH_HEIGHT / 2.0),
        );
        cx.simulate_click(middle, Modifiers::none());
        cx.run_until_parked();
        assert!(view.read_with(cx, |view, _| view.on));
        cx.simulate_click(middle, Modifiers::none());
        cx.run_until_parked();
        assert!(!view.read_with(cx, |view, _| view.on));
    }
}
