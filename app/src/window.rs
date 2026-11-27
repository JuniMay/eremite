//! The app's window: the header with the app's name and its tabs, the chosen
//! tab's view, and the footer with the buttons that act on the server.

use gpui::{
    ClickEvent, Context, FontWeight, IntoElement, ParentElement, Render, SharedString, Styled,
    Window, div, prelude::*, rgb, rgba,
};

use crate::theme;

/// A view of the window's tab row.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    /// The system, the requests and the log of all models.
    Overview,
    /// The Mac's memory as a map of tiles.
    Memory,
    /// The speeds, the requests and the jobs over the history window.
    History,
    /// One model at a time, with the views of its kind.
    Models,
    /// The model families to download and serve.
    Library,
}

impl Tab {
    /// The tabs in the order of the tab row.
    pub const ALL: [Tab; 5] = [
        Tab::Overview,
        Tab::Memory,
        Tab::History,
        Tab::Models,
        Tab::Library,
    ];

    /// Returns the tab's name on its button.
    pub fn name(self) -> &'static str {
        match self {
            Tab::Overview => "Overview",
            Tab::Memory => "Memory",
            Tab::History => "History",
            Tab::Models => "Models",
            Tab::Library => "Library",
        }
    }
}

/// The window's view: the tab that it shows.
pub struct MainWindow {
    /// The tab whose view the window shows.
    tab: Tab,
}

impl MainWindow {
    /// Returns a window view that shows the Overview tab.
    pub fn new() -> Self {
        Self { tab: Tab::Overview }
    }

    /// Returns the tab row: one button per tab, the chosen one in the accent.
    fn render_tabs(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .gap_0p5()
            .p_0p5()
            .rounded_full()
            .bg(rgb(theme::PANEL))
            .border_1()
            .border_color(rgba(theme::HAIRLINE))
            .children(Tab::ALL.map(|tab| {
                let chosen = tab == self.tab;
                div()
                    .id(tab.name())
                    .h(theme::CONTROL_HEIGHT)
                    .px_3()
                    .flex()
                    .items_center()
                    .rounded_full()
                    .text_size(theme::TEXT_SIZE)
                    .when(chosen, |button| {
                        button
                            .bg(rgba(theme::ACCENT_TINT))
                            .text_color(rgb(theme::ACCENT))
                            .font_weight(FontWeight::SEMIBOLD)
                    })
                    .when(!chosen, |button| button.font_weight(FontWeight::MEDIUM))
                    .child(tab.name())
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.tab = tab;
                        cx.notify();
                    }))
            }))
    }

    /// Returns the header: the app's name past the window's buttons, and the
    /// tab row in the middle.
    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .h(theme::HEADER_HEIGHT)
            .flex_none()
            .relative()
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .absolute()
                    .left(theme::NAME_LEFT)
                    .text_size(theme::NAME_SIZE)
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("eremite"),
            )
            .child(self.render_tabs(cx))
    }

    /// Returns the chosen tab's view.
    fn render_view(&self) -> impl IntoElement {
        div()
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .text_color(rgb(theme::INK_TERTIARY))
            .child(SharedString::from(format!(
                "{} waits for the server",
                self.tab.name()
            )))
    }

    /// Returns the footer: the buttons that open the settings and stop the
    /// server, at the right.
    fn render_footer(&self) -> impl IntoElement {
        div()
            .h(theme::FOOTER_HEIGHT)
            .flex_none()
            .bg(rgb(theme::GROUND))
            .px(theme::MARGIN)
            .flex()
            .items_center()
            .justify_end()
            .gap_2p5()
            .border_t_1()
            .border_color(rgba(theme::HAIRLINE))
            .child(footer_button(
                "settings",
                "Settings…",
                theme::INK,
                theme::HAIRLINE,
            ))
            .child(footer_button(
                "stop",
                "Stop server",
                theme::DANGER,
                theme::DANGER_OUTLINE,
            ))
    }
}

/// Returns a footer button named `id`, with `label` in `ink` inside an
/// outline of the color `outline`.
fn footer_button(
    id: &'static str,
    label: &'static str,
    ink: u32,
    outline: u32,
) -> impl IntoElement {
    div()
        .id(id)
        .h(theme::BUTTON_HEIGHT)
        .px_3p5()
        .flex()
        .items_center()
        .rounded_full()
        .bg(rgb(theme::GROUND))
        .border_1()
        .border_color(rgba(outline))
        .text_color(rgb(ink))
        .font_weight(FontWeight::MEDIUM)
        .child(label)
}

impl Render for MainWindow {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(theme::GROUND))
            .text_color(rgb(theme::INK))
            .text_size(theme::TEXT_SIZE)
            .child(self.render_header(cx))
            // A view taller than its room is cut at the footer, rather than
            // drawn under it.
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .child(self.render_view()),
            )
            .child(self.render_footer())
    }
}
