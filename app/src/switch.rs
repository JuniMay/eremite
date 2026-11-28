//! A switch: a round track, in the accent while it is on and in red while a
//! first click arms it, with a white knob at the track's end. The knob
//! slides when the switch moves.

use gpui::{
    Animation, AnimationExt, AnyElement, Div, ElementId, Stateful, Styled, div, ease_out_quint,
    prelude::*, px, rgb, rgba,
};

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
    /// Whether its knob slides now, as the switch just moved.
    pub slides: bool,
}

/// Returns the switch named `key`, which looks as `look` says. The caller
/// gives it its click and its tooltip.
pub fn render_switch(key: &str, look: SwitchLook) -> Stateful<Div> {
    let track = match (look.armed, look.on) {
        (true, _) => rgb(theme::DANGER),
        (false, true) => rgb(theme::ACCENT),
        (false, false) => rgba(OFF_TRACK),
    };
    let ends = (KNOB_INSET, SWITCH_WIDTH - KNOB_INSET - KNOB_SIZE);
    let (start, end) = if look.on { ends } else { (ends.1, ends.0) };
    let knob = div()
        .absolute()
        .top(px(KNOB_INSET))
        .size(px(KNOB_SIZE))
        .rounded_full()
        .bg(rgb(theme::GROUND))
        .shadow_sm();
    let knob: AnyElement = if look.slides {
        knob.with_animation(
            ElementId::Name(format!("{key}-knob-{}", look.on).into()),
            Animation::new(theme::FADE_IN).with_easing(ease_out_quint()),
            move |knob, share| knob.left(px(start + (end - start) * share)),
        )
        .into_any_element()
    } else {
        knob.left(px(end)).into_any_element()
    };
    div()
        .id(ElementId::Name(key.to_string().into()))
        .relative()
        .flex_none()
        .w(px(SWITCH_WIDTH))
        .h(px(SWITCH_HEIGHT))
        .rounded_full()
        .bg(track)
        .child(knob)
}
