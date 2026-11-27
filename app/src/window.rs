//! The app's window: the header with the app's name, its tabs and the
//! server's state, the chosen tab's view, and the footer with the server's
//! address and the buttons that act on the server.

use std::time::{SystemTime, UNIX_EPOCH};

use eremite_status_view::samples::{Samples, Windows as SampleWindows};
use eremite_status_view::status::Activity;
use futures::StreamExt;
use gpui::{
    AnyElement, ClickEvent, Context, FontWeight, IntoElement, ParentElement, Render, SharedString,
    Styled, Task, Window, div, prelude::*, rgb, rgba,
};

use crate::feed::{Reading, ServerStatus, start_feed};
use crate::history;
use crate::memory;
use crate::overview;
use crate::settings::ServerSettings;
use crate::text::render_message;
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

/// The window's view: the tab that it shows, and what it read of the server.
pub struct MainWindow {
    /// The tab whose view the window shows.
    tab: Tab,
    /// The server's host and port, or None when its settings could not be
    /// read.
    address: Option<String>,
    /// The server's latest status, once it answered.
    status: Option<ServerStatus>,
    /// Why the server gave no status, or why its settings could not be read.
    /// None while the server answers.
    trouble: Option<String>,
    /// The samples of the history window, from the server's answers.
    samples: Option<Samples>,
    /// The task that takes the feed's readings. The feed stops with it.
    _feed: Option<Task<()>>,
}

impl MainWindow {
    /// Returns a window view that shows the Overview tab and reads the status
    /// of the server of `settings`, or that shows why the settings could not
    /// be read.
    pub fn new(settings: Result<ServerSettings, String>, cx: &mut Context<Self>) -> Self {
        let mut view = Self {
            tab: Tab::Overview,
            address: None,
            status: None,
            trouble: None,
            samples: None,
            _feed: None,
        };
        match settings {
            Ok(settings) => {
                view.address = Some(settings.address.clone());
                let mut readings = start_feed(settings);
                view._feed = Some(cx.spawn(async move |window, cx| {
                    while let Some(reading) = readings.next().await {
                        let taken = window.update(cx, |window, cx| {
                            window.take_reading(reading);
                            cx.notify();
                        });
                        if taken.is_err() {
                            break;
                        }
                    }
                }));
            }
            Err(trouble) => view.trouble = Some(trouble),
        }
        view
    }

    /// Takes one reading of the feed: keeps the server's status and adds its
    /// sample, or keeps why there was none.
    fn take_reading(&mut self, reading: Reading) {
        match reading {
            Reading::Status { at, status } => {
                let windows = SampleWindows {
                    now: status.windows.now,
                    recent: status.windows.recent,
                    history: status.windows.history,
                };
                let samples = match self.samples.take() {
                    Some(samples) if samples.windows == windows => samples,
                    _ => Samples::new(windows),
                };
                let statuses: Vec<_> = status.models.iter().map(|m| m.status.clone()).collect();
                let samples = self.samples.insert(samples);
                samples.add_sample(at, &statuses);
                self.status = Some(*status);
                self.trouble = None;
            }
            Reading::Unreachable(reason) => self.trouble = Some(reason),
        }
    }

    /// Returns what the header's right side says of the server: whether it
    /// serves, and how many requests run and wait.
    fn render_server_state(&self) -> impl IntoElement {
        let (dot, state, detail) = match (&self.status, &self.trouble) {
            (_, Some(_)) => (theme::INK_TERTIARY, "Not reachable", String::new()),
            (Some(status), None) => (
                theme::ACCENT,
                "Serving",
                format!(
                    "{} running · {} waiting",
                    status.count_requests(Activity::Waiting, false),
                    status.count_requests(Activity::Waiting, true)
                ),
            ),
            (None, None) => (theme::INK_TERTIARY, "Connecting", String::new()),
        };
        div()
            .absolute()
            .right(theme::MARGIN)
            .flex()
            .items_center()
            .gap_1p5()
            .child(div().size(theme::DOT_SIZE).rounded_full().bg(rgb(dot)))
            .child(div().font_weight(FontWeight::MEDIUM).child(state))
            .child(div().text_color(rgb(theme::INK_TERTIARY)).child(detail))
    }

    /// Returns what the footer's left side says: the server's address, how
    /// long it has been up and how many models are loaded, or why it gives no
    /// status.
    fn describe_server(&self) -> String {
        let address = self.address.as_deref().unwrap_or("no server");
        match (&self.status, &self.trouble) {
            (_, Some(trouble)) => format!("{address} · {trouble}"),
            (Some(status), None) => {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |since| since.as_secs());
                let loaded = status.models.iter().filter(|m| m.status.loaded).count();
                format!(
                    "{address} · up {} · {loaded} of {} models loaded",
                    format_duration(now.saturating_sub(status.started)),
                    status.models.len()
                )
            }
            (None, None) => format!("{address} · connecting"),
        }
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

    /// Returns the header: the app's name past the window's buttons, the tab
    /// row in the middle, and the server's state at the right.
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
            .child(self.render_server_state())
    }

    /// Returns the chosen tab's view, or why the server gives no status.
    fn render_view(&self) -> AnyElement {
        if let (None, Some(status), Some(samples)) = (&self.trouble, &self.status, &self.samples) {
            match self.tab {
                Tab::Overview => return overview::render_overview(status, samples),
                Tab::Memory => return memory::render_memory(status),
                Tab::History => return history::render_history(status, samples),
                Tab::Models | Tab::Library => {}
            }
        }
        let text = match (&self.trouble, &self.status) {
            (Some(trouble), _) => format!("The server gives no status: {trouble}"),
            (None, None) => "Waiting for the server's first answer".to_string(),
            (None, Some(_)) => format!("{} is not built yet", self.tab.name()),
        };
        render_message(text)
    }

    /// Returns the footer: the server's address and state at the left, and the
    /// buttons that open the settings and stop the server at the right.
    fn render_footer(&self) -> impl IntoElement {
        div()
            .h(theme::FOOTER_HEIGHT)
            .flex_none()
            .bg(rgb(theme::GROUND))
            .px(theme::MARGIN)
            .flex()
            .items_center()
            .gap_2p5()
            .border_t_1()
            .border_color(rgba(theme::HAIRLINE))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(theme::SMALL_TEXT_SIZE)
                    .text_color(rgb(theme::INK_TERTIARY))
                    .child(SharedString::from(self.describe_server())),
            )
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

/// Returns `seconds` in words of the largest units: "45 s", "3 min",
/// "1 h 02 min" or "2 d 03 h".
fn format_duration(seconds: u64) -> String {
    /// The seconds of a minute.
    const MINUTE: u64 = 60;
    /// The seconds of an hour.
    const HOUR: u64 = 60 * MINUTE;
    /// The seconds of a day.
    const DAY: u64 = 24 * HOUR;
    match seconds {
        s if s < MINUTE => format!("{s} s"),
        s if s < HOUR => format!("{} min", s / MINUTE),
        s if s < DAY => format!("{} h {:02} min", s / HOUR, s % HOUR / MINUTE),
        s => format!("{} d {:02} h", s / DAY, s % DAY / HOUR),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A duration reads in its two largest units.
    #[test]
    fn a_duration_reads_in_its_largest_units() {
        assert_eq!(format_duration(45), "45 s");
        assert_eq!(format_duration(3 * 60 + 20), "3 min");
        assert_eq!(format_duration(3600 + 2 * 60), "1 h 02 min");
        assert_eq!(format_duration(2 * 86400 + 3 * 3600), "2 d 03 h");
    }
}
