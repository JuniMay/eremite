//! The bar that the views share: parts of a whole stacked from the left on a
//! round track. Each part runs from the bar's start to its own end, under the
//! parts before it, so that every part ends round and the parts meet in round
//! joints. A part shorter than the bar is tall is the bar's round start, cut
//! at the part's end, so that it keeps the bar's shape however small it is.
//! Resting the pointer on a part shows its tooltip. A tall bar can name its
//! parts inside them, where the names fit.

use gpui::{
    ElementId, IntoElement, ParentElement, Pixels, SharedString, Styled, TextRun, canvas, div,
    point, prelude::*, px, relative, rgb, rgba,
};

use crate::theme;
use crate::tooltip::show_on_hover;

/// The room between a part's label and the part's ends, where the round ends
/// curve in.
const LABEL_PAD: f32 = 8.0;

/// The label inside a part of a bar.
#[derive(Clone, Debug, PartialEq)]
pub struct PartLabel {
    /// The texts that the label may show, the longest first: the first that
    /// fits the part shows, and none when none fits.
    pub texts: Vec<String>,
    /// The color of its text.
    pub ink: u32,
}

/// Returns the bar `id` of `height`, as render_bar draws it, with the label
/// of each of `parts` from `labels` inside the part, where it fits.
pub fn render_labeled_bar(
    id: impl Into<ElementId>,
    parts: Vec<BarPart>,
    labels: Vec<PartLabel>,
    track_tip: Option<String>,
    height: Pixels,
) -> impl IntoElement {
    let mut end = 0.0;
    let spans: Vec<(f32, f32)> = parts
        .iter()
        .map(|part| {
            let start = end;
            end = (end + part.share.max(0.0)).min(1.0);
            (start as f32, end as f32)
        })
        .collect();
    // The labels paint over the parts and take no pointer, so that the parts
    // under them keep their tooltips.
    let names = canvas(
        |_, _, _| {},
        move |bounds, _, window, cx| {
            let font = window.text_style().font();
            for (&(start, end), label) in spans.iter().zip(&labels) {
                let left = bounds.origin.x + bounds.size.width * start;
                let room = bounds.size.width * (end - start) - px(2.0 * LABEL_PAD);
                let shaped = label.texts.iter().find_map(|text| {
                    let run = TextRun {
                        len: text.len(),
                        font: font.clone(),
                        color: rgb(label.ink).into(),
                        background_color: None,
                        underline: None,
                        strikethrough: None,
                    };
                    let line = window.text_system().shape_line(
                        SharedString::from(text.clone()),
                        theme::SMALL_TEXT_SIZE,
                        &[run],
                        None,
                    );
                    (line.width <= room).then_some(line)
                });
                if let Some(line) = shaped {
                    let origin = point(left + px(LABEL_PAD), bounds.origin.y);
                    let _ = line.paint(origin, bounds.size.height, window, cx);
                }
            }
        },
    )
    .absolute()
    .top_0()
    .left_0()
    .size_full();
    div()
        .relative()
        .w_full()
        .child(render_bar(id, parts, track_tip, height))
        .child(names)
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Context, Render, TestAppContext, Window};

    /// The width of the tests' bar.
    const BAR_WIDTH: f32 = 200.0;
    /// The height of the tests' bar.
    const BAR_HEIGHT: f32 = 24.0;

    /// A view of one bar with one part of the share that it holds.
    struct OneBar(f64);

    impl Render for OneBar {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let part = BarPart {
                share: self.0,
                color: theme::ACCENT,
                tip: None,
            };
            let bar = render_bar("bar", vec![part], None, px(BAR_HEIGHT));
            div().w(px(BAR_WIDTH)).child(bar)
        }
    }

    /// A part keeps its round left end however small its share: what draws it
    /// is never narrower than the bar is tall.
    #[gpui::test]
    fn a_small_part_keeps_its_round_end(cx: &mut TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| OneBar(0.005));
        let part = cx.debug_bounds("bar-part-0").expect("the part showed");
        assert!(
            part.size.width >= px(BAR_HEIGHT),
            "the part is drawn {:?} wide",
            part.size.width
        );
    }
}
