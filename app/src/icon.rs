//! The app's icons on screen: an icon of its assets, painted in the ink of
//! the text around it, and a small round-cornered button that shows one.

use gpui::{
    Canvas, Div, ElementId, InteractiveElement, ParentElement, SharedString, Stateful, Styled,
    TransformationMatrix, canvas, div, px, rgb, rgba,
};

use crate::theme;

/// The size of an icon button.
pub const ICON_BUTTON_SIZE: f32 = 22.0;
/// The size of the icon in an icon button.
const BUTTON_ICON_SIZE: f32 = 14.0;
/// The radius of an icon button's corners.
const ICON_BUTTON_RADIUS: f32 = 6.0;

/// Returns the icon at `path` among the app's assets, such as
/// icons/server.svg, `size` wide and high, in the ink of the text around it,
/// so that it fades with it. An icon that cannot paint leaves its room empty.
pub fn render_icon(path: &'static str, size: f32) -> Canvas<()> {
    let path = SharedString::from(path);
    canvas(
        |_, _, _| (),
        move |bounds, (), window, cx| {
            let color = window.text_style().color;
            let unit = TransformationMatrix::unit();
            let _ = window.paint_svg(bounds, path, unit, color, cx);
        },
    )
    .size(px(size))
}

/// Returns a button named `id` that shows the icon at `path`, in the
/// secondary ink, on a light shade while the pointer is on it. The caller
/// gives it its click and its tooltip.
pub fn render_icon_button(id: impl Into<ElementId>, path: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .flex_none()
        .size(px(ICON_BUTTON_SIZE))
        .rounded(px(ICON_BUTTON_RADIUS))
        .flex()
        .items_center()
        .justify_center()
        .text_color(rgb(theme::INK_SECONDARY))
        .hover(|button| button.bg(rgba(theme::TRACK)))
        .child(render_icon(path, BUTTON_ICON_SIZE))
}
