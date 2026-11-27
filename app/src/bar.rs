//! The bar that the views share: parts of a whole stacked from the left on a
//! round track. Each part runs from the bar's start to its own end, under the
//! parts before it, so that every part ends round and the parts meet in round
//! joints. A part shorter than the bar is tall is the bar's round start, cut
//! at the part's end, so that it keeps the bar's shape however small it is.
//! Resting the pointer on a part shows its tooltip.

use gpui::{
    ElementId, IntoElement, ParentElement, Pixels, Styled, div, prelude::*, relative, rgb, rgba,
};

use crate::theme;
use crate::tooltip::show_on_hover;

/// A part of a bar.
#[derive(Clone, Debug, PartialEq)]
pub struct BarPart {
    /// Its share of the bar's whole, from 0 to 1.
    pub share: f64,
    /// Its color.
    pub color: u32,
    /// What its tooltip says, or None for no tooltip.
    pub tip: Option<String>,
}

/// Returns the bar `id` of `height`, with `parts` stacked from the left on
/// its track. Resting the pointer on the track shows `track_tip`, if any.
pub fn render_bar(
    id: impl Into<ElementId>,
    parts: Vec<BarPart>,
    track_tip: Option<String>,
    height: Pixels,
) -> impl IntoElement {
    let mut end = 0.0;
    let ends: Vec<f64> = parts
        .iter()
        .map(|part| {
            end += part.share.max(0.0);
            end.min(1.0)
        })
        .collect();
    // The longest run lies at the bottom, so that each part shows where it
    // ends, and the pointer rests on the part that it shows. Each run cuts a
    // round capsule, at least as wide as the bar is tall, at the run's end.
    let runs = parts
        .into_iter()
        .zip(ends)
        .enumerate()
        .rev()
        .map(|(index, (part, end))| {
            let capsule = div()
                .absolute()
                .top_0()
                .left_0()
                .h_full()
                .w_full()
                .min_w(height)
                .rounded_full()
                .bg(rgb(part.color))
                .debug_selector(move || format!("bar-part-{index}"));
            let run = div()
                .id(index)
                .absolute()
                .top_0()
                .left_0()
                .h_full()
                .w(relative(end as f32))
                .overflow_hidden()
                .child(capsule);
            match part.tip {
                Some(tip) => run.block_mouse_except_scroll().on_hover(show_on_hover(tip)),
                None => run,
            }
        });
    let track = div()
        .id(id)
        .relative()
        .w_full()
        .h(height)
        .rounded_full()
        .bg(rgba(theme::TRACK));
    match track_tip {
        Some(tip) => track.on_hover(show_on_hover(tip)),
        None => track,
    }
    .children(runs)
}
