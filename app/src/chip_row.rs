//! A row of chips that scrolls sideways when they do not all fit: then round
//! arrows at its ends bring the next hidden chip into view, and the row fades
//! out at an end where more chips lie past it. The Models tab's models and the
//! log's sources use it.

use gpui::{
    AnyElement, ClickEvent, Context, Div, ElementId, IntoElement, ParentElement, PathBuilder,
    ScrollHandle, Stateful, Styled, canvas, div, linear_color_stop, linear_gradient, point,
    prelude::*, px, rgb, rgba,
};

use crate::theme;

/// The width and height of the chevron in an arrow beside the chips.
const CHEVRON_SIZE: (f32, f32) = (5.0, 9.0);
/// The width of the chevron's line.
const CHEVRON_STROKE: f32 = 1.5;
/// The width of the fade at an end of the row where more chips lie past it.
const EDGE_FADE_WIDTH: f32 = 28.0;
/// The angle of a gradient that runs from left to right, in degrees from the
/// top, clockwise.
const GRADIENT_TO_RIGHT: f32 = 90.0;

/// Which way an arrow beside the chips scrolls their row.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Slide {
    /// Back, to the chips before.
    Back,
    /// On, to the chips after.
    On,
}

/// Returns the row named `key` of `chips`, each `height` points high, on the
/// window's ground. `scroll` keeps the row's scroll; in the frame before, it
/// tells whether the chips overflow and how far the row has scrolled.
pub fn render_chip_row<V: 'static>(
    key: &str,
    (chips, height): (Vec<AnyElement>, f32),
    scroll: &ScrollHandle,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let count = chips.len();
    let most = scroll.max_offset().width;
    let overflows = most > px(0.0);
    let scrolled = -scroll.offset().x;
    let (more_before, more_after) = (scrolled > px(0.0), scrolled < most);
    let fade = |at_left: bool| {
        let (from, to) = if at_left {
            (rgb(theme::GROUND), rgba(theme::CLEAR_GROUND))
        } else {
            (rgba(theme::CLEAR_GROUND), rgb(theme::GROUND))
        };
        div()
            .absolute()
            .top_0()
            .bottom_0()
            .w(px(EDGE_FADE_WIDTH))
            .when(at_left, |fade| fade.left_0())
            .when(!at_left, |fade| fade.right_0())
            .bg(linear_gradient(
                GRADIENT_TO_RIGHT,
                linear_color_stop(from, 0.0),
                linear_color_stop(to, 1.0),
            ))
    };
    let arrow = |slide: Slide, enabled: bool, cx: &mut Context<V>| {
        let name = ElementId::Name(format!("{key}-{slide:?}").into());
        render_arrow((name, height), (slide, enabled), (scroll, count), cx)
    };
    let earlier = overflows.then(|| arrow(Slide::Back, more_before, cx));
    let later = overflows.then(|| arrow(Slide::On, more_after, cx));
    div()
        .flex()
        .items_center()
        .gap_1p5()
        .children(earlier)
        .child(
            div()
                .relative()
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .id(ElementId::Name(key.to_string().into()))
                        .overflow_x_scroll()
                        .track_scroll(scroll)
                        .flex()
                        .gap_1p5()
                        .children(chips),
                )
                .when(overflows && more_before, |row| row.child(fade(true)))
                .when(overflows && more_after, |row| row.child(fade(false))),
        )
        .children(later)
}

/// Returns the chip that an arrow going `slide` brings into view: going on,
/// the first chip that ends past the row's right edge; going back, the last
/// that starts before its left edge. `view` is the row's left and right edge,
/// and `spans` each chip's left and right edge where it now shows. None when
/// every chip that way shows whole.
fn find_chip_to_show(view: (f32, f32), spans: &[(f32, f32)], slide: Slide) -> Option<usize> {
    /// The part of a point by which a chip may pass an edge and still count
    /// as shown whole: layout rounds edges to fractions of a point.
    const EDGE_SLACK: f32 = 0.5;
    match slide {
        Slide::On => spans
            .iter()
            .position(|&(_, right)| right > view.1 + EDGE_SLACK),
        Slide::Back => spans
            .iter()
            .rposition(|&(left, _)| left < view.0 - EDGE_SLACK),
    }
}

/// Returns the arrow named `name`, `size` points round, that scrolls the row
/// `scroll` of `count` chips going `slide`, or a dimmed arrow when `enabled`
/// is false: a round button with a chevron.
fn render_arrow<V: 'static>(
    (name, size): (ElementId, f32),
    (slide, enabled): (Slide, bool),
    (scroll, count): (&ScrollHandle, usize),
    cx: &mut Context<V>,
) -> Stateful<Div> {
    let chevron = canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let center = bounds.center();
            let (half_width, half_height) = (px(CHEVRON_SIZE.0 / 2.0), px(CHEVRON_SIZE.1 / 2.0));
            let (tip, tail) = match slide {
                Slide::Back => (center.x - half_width, center.x + half_width),
                Slide::On => (center.x + half_width, center.x - half_width),
            };
            let mut path = PathBuilder::stroke(px(CHEVRON_STROKE));
            path.move_to(point(tail, center.y - half_height));
            path.line_to(point(tip, center.y));
            path.line_to(point(tail, center.y + half_height));
            if let Ok(path) = path.build() {
                window.paint_path(path, rgb(theme::INK_SECONDARY));
            }
        },
    )
    .size_full();
    let arrow = div()
        .id(name)
        .flex_none()
        .size(px(size))
        .rounded_full()
        .bg(rgb(theme::GROUND))
        .border_1()
        .border_color(rgba(theme::HAIRLINE))
        .child(chevron);
    if !enabled {
        return arrow.opacity(theme::DISABLED_OPACITY);
    }
    let scroll = scroll.clone();
    arrow
        .hover(|arrow| arrow.bg(rgb(theme::PANEL)))
        .on_click(cx.listener(move |_, _: &ClickEvent, _, cx| {
            let view = scroll.bounds();
            let shift = scroll.offset().x;
            let spans: Vec<(f32, f32)> = (0..count)
                .filter_map(|index| scroll.bounds_for_item(index))
                .map(|chip| {
                    (
                        f32::from(chip.left() + shift),
                        f32::from(chip.right() + shift),
                    )
                })
                .collect();
            let edges = (f32::from(view.left()), f32::from(view.right()));
            if let Some(index) = find_chip_to_show(edges, &spans, slide) {
                scroll.scroll_to_item(index);
                cx.notify();
            }
        }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_arrow_shows_the_next_chip_that_its_way_hides() {
        // a row from 0 to 300 that scrolled 50 points on: the first chip is
        // cut at the left, the third at the right
        let spans = [(-50.0, 70.0), (76.0, 196.0), (202.0, 322.0)];
        assert_eq!(find_chip_to_show((0.0, 300.0), &spans, Slide::On), Some(2));
        assert_eq!(
            find_chip_to_show((0.0, 300.0), &spans, Slide::Back),
            Some(0)
        );
        // chips that pass an edge by less than the slack count as whole
        let spans = [(0.0, 120.0), (126.0, 300.3)];
        assert_eq!(find_chip_to_show((0.0, 300.0), &spans, Slide::On), None);
        assert_eq!(find_chip_to_show((0.0, 300.0), &spans, Slide::Back), None);
    }
}
