//! The tooltip that a part of a view shows while the pointer rests on it: one
//! short line on a dark ground.

use gpui::{
    AnyView, App, AppContext, Context, IntoElement, ParentElement, Render, SharedString, Styled,
    Window, div, rgb,
};

use crate::theme;

/// A tooltip's view: its line.
pub struct Tooltip {
    /// The tooltip's text.
    text: SharedString,
}

impl Render for Tooltip {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .px_2()
            .py_1()
            .rounded_md()
            .bg(rgb(theme::INK))
            .text_color(rgb(theme::GROUND))
            .text_size(theme::SMALL_TEXT_SIZE)
            .child(self.text.clone())
    }
}

/// Returns what builds the tooltip of `text`, for an element's `tooltip`.
pub fn show_tooltip(
    text: impl Into<SharedString>,
) -> impl Fn(&mut Window, &mut App) -> AnyView + 'static {
    let text = text.into();
    move |_, cx| {
        let text = text.clone();
        cx.new(|_| Tooltip { text }).into()
    }
}
