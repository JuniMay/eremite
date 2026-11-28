//! The app's window: the header with the app's name, its tabs and the
//! server's state, the chosen tab's view, and the footer with the server's
//! address and the buttons that act on the server.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;

use eremite_status_view::samples::{Samples, Windows as SampleWindows};
use eremite_status_view::status::Activity;
use futures::StreamExt;
use gpui::{
    AnyElement, ClickEvent, Context, DispatchPhase, Div, FocusHandle, FontWeight, IntoElement,
    MouseDownEvent, MouseExitEvent, MouseMoveEvent, ParentElement, Pixels, Render, ScrollHandle,
    SharedString, Size, Stateful, Styled, Subscription, Task, Window, WindowHandle, canvas, div,
    prelude::*, rgb, rgba,
};

use crate::feed::{Reading, ServerStatus, ask_session_text, ask_to_delete_session, start_feed};
use crate::history;
use crate::log_view::LogView;
use crate::memory;
use crate::models::{self, ModelsChoice, find_chosen_session};
use crate::motion::{ChoiceLook, fade_in, lay_over, show_choice};
use crate::overview;
use crate::settings::ServerSettings;
use crate::settings_window::{SettingsWindow, open_settings_window};
use crate::text::render_message;
use crate::text_field::{TextField, TextFieldEvent};
use crate::theme;
use crate::tooltip::{hide_tooltip, note_pointer_move, render_tooltips};
use eremite_status_view::session::SessionText;

/// What the log's search field shows while it is empty.
const LOG_SEARCH_PLACEHOLDER: &str = "Search";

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
    /// The window's own focus, which a click outside the fields takes, so
    /// that a field's editing ends.
    focus: FocusHandle,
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
    /// What the Models tab chose.
    models: ModelsChoice,
    /// The server's settings, for the requests that the views ask for.
    settings: Option<ServerSettings>,
    /// The text of the session that the Models tab shows, with its model's
    /// name, once the server answered.
    session_text: Option<(String, SessionText)>,
    /// The model, the session and the session's tokens whose text the window
    /// asked for last.
    text_asked: Option<(String, u64, u64)>,
    /// The task that asks for a session's text.
    _text_task: Option<Task<()>>,
    /// The scroll of the session panel's messages.
    session_scroll: ScrollHandle,
    /// The scroll of the Models tab's row of chips.
    chips_scroll: ScrollHandle,
    /// The memory map's size in the last frame, at which the Memory tab lays
    /// out its tiles.
    memory_map_size: Rc<Cell<Size<Pixels>>>,
    /// The task that takes the feed's readings. The feed stops with it.
    _feed: Option<Task<()>>,
    /// The server's settings file, which the Settings window edits, or None
    /// when there is no home folder to find it in.
    settings_path: Option<PathBuf>,
    /// The Settings window, once it opened.
    settings_window: Option<WindowHandle<SettingsWindow>>,
    /// The server's log, which Overview shows.
    log: LogView,
    /// The subscription to the changes of the log's search field.
    _log_search: Subscription,
}

impl MainWindow {
    /// Returns a window view, in `window`, that shows the Overview tab and
    /// reads the status of the server of `settings`, read from the settings
    /// file at `settings_path`, or that shows why the settings could not be
    /// read.
    pub fn new(
        settings: Result<ServerSettings, String>,
        settings_path: Option<PathBuf>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let search =
            cx.new(|cx| TextField::new("", LOG_SEARCH_PLACEHOLDER, window, cx).searching());
        let log_search = cx.subscribe(&search, |view, _, event, cx| {
            if let TextFieldEvent::Changed(text) = event {
                view.log.search(text);
                cx.notify();
            }
        });
        let mut view = Self {
            settings_path,
            settings_window: None,
            log: LogView::new(search),
            _log_search: log_search,
            tab: Tab::Overview,
            focus: cx.focus_handle(),
            address: None,
            status: None,
            trouble: None,
            samples: None,
            models: ModelsChoice::default(),
            settings: None,
            session_text: None,
            text_asked: None,
            _text_task: None,
            session_scroll: ScrollHandle::new(),
            chips_scroll: ScrollHandle::new(),
            memory_map_size: Rc::new(Cell::new(Size::default())),
            _feed: None,
        };
        match settings {
            Ok(settings) => {
                view.address = Some(settings.address.clone());
                view.settings = Some(settings.clone());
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
            Reading::Log {
                lines,
                kept,
                restarted,
            } => self.log.take(lines, kept, restarted),
            Reading::Unreachable(reason) => self.trouble = Some(reason),
        }
    }

    /// Asks the server for the text of the session that the Models tab shows,
    /// when its model, the session or its tokens changed since the last ask.
    /// The newest messages of a new session show first.
    fn ask_shown_session_text(&mut self, cx: &mut Context<Self>) {
        let (Some(status), Some(settings)) = (&self.status, &self.settings) else {
            return;
        };
        if self.tab != Tab::Models || self.models.panel_closed {
            return;
        }
        let Some(model) = status.models.get(self.models.model) else {
            return;
        };
        let sessions = &model.status.sessions;
        let Some(index) = find_chosen_session(sessions, self.models.session) else {
            return;
        };
        let session = &sessions[index];
        let asked = (model.id.clone(), session.number, session.tokens);
        if self.text_asked.as_ref() == Some(&asked) {
            return;
        }
        let new_session = self
            .text_asked
            .as_ref()
            .is_none_or(|(id, number, _)| (id, *number) != (&asked.0, asked.1));
        self.text_asked = Some(asked);
        let (settings, id, number) = (settings.clone(), model.id.clone(), session.number);
        self._text_task = Some(cx.spawn(async move |window, cx| {
            let fetch_id = id.clone();
            let text = cx
                .background_spawn(async move { ask_session_text(&settings, &fetch_id, number) })
                .await;
            let _ = window.update(cx, |window, cx| {
                if let Ok(text) = text {
                    window.session_text = Some((id, text));
                    if new_session {
                        window.session_scroll.scroll_to_bottom();
                    }
                }
                cx.notify();
            });
        }));
    }

    /// Asks the server to delete the state that the session panel asked to
    /// delete, if it asked.
    fn send_asked_deletion(&mut self, cx: &mut Context<Self>) {
        let Some(number) = self.models.delete_asked.take() else {
            return;
        };
        let (Some(status), Some(settings)) = (&self.status, &self.settings) else {
            return;
        };
        let Some(model) = status.models.get(self.models.model) else {
            return;
        };
        let (settings, id) = (settings.clone(), model.id.clone());
        cx.background_spawn(async move {
            // A failed deletion leaves the session in the tree, which shows it.
            let _ = ask_to_delete_session(&settings, &id, number);
        })
        .detach();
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

    /// Returns what the footer's left side says: the server's address, and
    /// why the server gives no status, if it gives none.
    fn describe_server(&self) -> String {
        let address = self.address.as_deref().unwrap_or("no server");
        match &self.trouble {
            Some(trouble) => format!("{address} · {trouble}"),
            None => address.to_string(),
        }
    }

    /// Returns the tab row: one button per tab, the chosen one in the accent.
    /// A tab keeps its size when it is chosen.
    fn render_tabs(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let plain = ChoiceLook {
            ground: theme::PANEL,
            outline: theme::PANEL,
            ink: theme::INK,
        };
        let picked_ground = lay_over(theme::ACCENT_TINT, theme::PANEL);
        let picked = ChoiceLook {
            ground: picked_ground,
            outline: picked_ground,
            ink: theme::ACCENT,
        };
        div()
            .flex()
            .gap_0p5()
            .p_0p5()
            .rounded_full()
            .bg(rgb(theme::PANEL))
            .border_1()
            .border_color(rgba(theme::HAIRLINE))
            .children(Tab::ALL.map(|tab| {
                let button = div()
                    .id(tab.name())
                    .h(theme::CONTROL_HEIGHT)
                    .px_3()
                    .flex()
                    .items_center()
                    .rounded_full()
                    .text_size(theme::TEXT_SIZE)
                    .font_weight(FontWeight::MEDIUM)
                    .child(tab.name())
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.tab = tab;
                        hide_tooltip(cx);
                        cx.notify();
                    }));
                show_choice(
                    button,
                    ("chosen-tab", tab as usize),
                    tab == self.tab,
                    (plain, picked),
                )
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
    /// `window` measures the views' labels.
    fn render_view(&self, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        if let (None, Some(status), Some(samples)) = (&self.trouble, &self.status, &self.samples) {
            match self.tab {
                Tab::Overview => {
                    return overview::render_overview(status, samples, (&self.log, find_log), cx);
                }
                Tab::Memory => {
                    let view = cx.entity_id();
                    return memory::render_memory(status, &self.memory_map_size, view, window);
                }
                Tab::History => return history::render_history(status, samples),
                Tab::Models => {
                    let model = status.models.get(self.models.model).map(|model| &model.id);
                    let text = self
                        .session_text
                        .as_ref()
                        .filter(|(id, _)| Some(id) == model)
                        .map(|(_, text)| text);
                    return models::render_models(
                        status,
                        (self.models, find_models_choice),
                        (text, &self.session_scroll),
                        &self.chips_scroll,
                        cx,
                    );
                }
                Tab::Library => {}
            }
        }
        let text = match (&self.trouble, &self.status) {
            (Some(trouble), _) => format!("The server gives no status: {trouble}"),
            (None, None) => "Waiting for the server's first answer".to_string(),
            (None, Some(_)) => format!("{} is not built yet", self.tab.name()),
        };
        render_message(text)
    }

    /// Brings the Settings window forward, or opens it on the settings file.
    fn open_settings(&mut self, cx: &mut Context<Self>) {
        if let Some(handle) = self.settings_window
            && handle
                .update(cx, |_, window, _| window.activate_window())
                .is_ok()
        {
            return;
        }
        if let Some(path) = self.settings_path.clone() {
            self.settings_window = open_settings_window(path, cx);
        }
    }

    /// Returns the footer: the server's address and state at the left, and the
    /// buttons that open the settings and stop the server at the right.
    fn render_footer(&self, cx: &mut Context<Self>) -> impl IntoElement {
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
            .child(
                footer_button("settings", "Settings", theme::INK, theme::HAIRLINE)
                    .on_click(cx.listener(|view, _: &ClickEvent, _, cx| view.open_settings(cx))),
            )
            .child(footer_button(
                "stop",
                "Stop server",
                theme::DANGER,
                theme::DANGER_OUTLINE,
            ))
    }
}

/// Returns an element that hears every press in the window and gives the
/// window its own focus, `focus`, before the pressed element hears the press:
/// a press outside the fields ends a field's editing, and a pressed field
/// takes the focus back. It listens to the window itself, so the elements
/// that block the pointer cannot hide a press from it.
fn render_press_watch(focus: FocusHandle) -> impl IntoElement {
    canvas(
        |_, _, _| {},
        move |_, _, window, _| {
            window.on_mouse_event(move |_: &MouseDownEvent, phase, window, _| {
                if phase == DispatchPhase::Capture {
                    window.focus(&focus);
                }
            });
        },
    )
    .absolute()
    .size_full()
}

/// Returns an element that hears every move of the pointer in the window,
/// and the pointer leaving it, for the tooltips. It listens to the window
/// itself, so the elements that block the pointer cannot hide a move from it.
fn render_pointer_watch() -> impl IntoElement {
    canvas(
        |_, _, _| {},
        |_, _, window, _| {
            window.on_mouse_event(|_: &MouseMoveEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble {
                    note_pointer_move(window, cx);
                }
            });
            window.on_mouse_event(|_: &MouseExitEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble {
                    hide_tooltip(cx);
                    window.refresh();
                }
            });
        },
    )
    .absolute()
    .size_full()
}

/// Returns what the Models tab chose, in `window`.
fn find_models_choice(window: &mut MainWindow) -> &mut ModelsChoice {
    &mut window.models
}

/// Returns the log of `window`, which Overview's chips change.
fn find_log(window: &mut MainWindow) -> &mut LogView {
    &mut window.log
}

/// Returns a footer button named `id`, with `label` in `ink` inside an
/// outline of the color `outline`.
fn footer_button(id: &'static str, label: &'static str, ink: u32, outline: u32) -> Stateful<Div> {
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
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // The space above a view's first row: with the room under the tabs in
        // the header, it keeps the first row a gap below the tabs.
        let view_top = theme::GAP - (theme::HEADER_HEIGHT - theme::CONTROL_HEIGHT) / 2.0;
        self.ask_shown_session_text(cx);
        self.send_asked_deletion(cx);
        div()
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(theme::GROUND))
            .text_color(rgb(theme::INK))
            .text_size(theme::TEXT_SIZE)
            .child(self.render_header(cx))
            .child(div().flex_none().h(view_top))
            // A view taller than its room is cut at the footer, rather than
            // drawn under it.
            .child(fade_in(
                div()
                    .flex_1()
                    .min_h_0()
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .child(self.render_view(window, cx)),
                ("view", self.tab as usize),
            ))
            .child(self.render_footer(cx))
            .child(render_press_watch(self.focus.clone()))
            .child(render_pointer_watch())
            .children(render_tooltips(cx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Entity, Focusable, Modifiers, TestAppContext, VisualTestContext, point, px};

    /// The status of the tests' server: one chat model, with no requests.
    const STATUS_ANSWER: &str = r#"{
        "object": "server.status", "started": 1700000000,
        "windows": {"now": 5, "recent": 60, "history": 60}, "sample_seconds": 0.5,
        "control": {"state": "running"},
        "models": [{"id": "first", "kind": "chat", "folder": "/m/first",
            "status": {"loaded": true, "requests": []}}]
    }"#;

    /// A click on the main window outside the log's search field ends the
    /// field's editing.
    #[gpui::test]
    fn a_click_elsewhere_ends_the_log_search(cx: &mut TestAppContext) {
        let (main, cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            MainWindow::new(settings, None, window, cx)
        });
        let status: ServerStatus = serde_json::from_str(STATUS_ANSWER).unwrap();
        main.update(cx, |main, cx| {
            let status = Box::new(status);
            main.take_reading(Reading::Status { at: 0.0, status });
            cx.notify();
        });
        let search = main.read_with(cx, |main, _| main.log.find_search_field().clone());
        let is_editing = |cx: &mut VisualTestContext| {
            cx.update(|window, cx| search.focus_handle(cx).is_focused(window))
        };
        cx.update(|window, cx| window.focus(&search.focus_handle(cx)));
        assert!(is_editing(cx));
        // The footer's left end, where the server's state shows.
        let viewport = cx.update(|window, _| window.viewport_size());
        let outside = point(theme::MARGIN, viewport.height - theme::FOOTER_HEIGHT / 2.0);
        cx.simulate_click(outside, Modifiers::none());
        assert!(!is_editing(cx), "the search field kept its focus");
    }

    /// A click on the log's search field starts its editing, and a second
    /// click keeps it: the field takes the focus back from the window, which
    /// takes it first at each press.
    #[gpui::test]
    fn a_click_on_the_log_search_edits_it(cx: &mut TestAppContext) {
        let (main, cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            // No settings file, log or models folder.
            MainWindow::new(settings, Default::default(), window, cx)
        });
        let status: ServerStatus = serde_json::from_str(STATUS_ANSWER).unwrap();
        main.update(cx, |main, cx| {
            let status = Box::new(status);
            main.take_reading(Reading::Status { at: 0.0, status });
            cx.notify();
        });
        let search = main.read_with(cx, |main, _| main.log.find_search_field().clone());
        let line = search.read_with(cx, |field, _| field.find_line_bounds());
        let middle = line.expect("the search field showed").center();
        let is_editing = |cx: &mut VisualTestContext| {
            cx.update(|window, cx| search.focus_handle(cx).is_focused(window))
        };
        cx.simulate_click(middle, Modifiers::none());
        assert!(is_editing(cx), "the first click did not start the editing");
        cx.simulate_click(middle, Modifiers::none());
        assert!(is_editing(cx), "the second click ended the editing");
    }

    /// The side of a square, at the window's top left corner, that blocks the
    /// mouse.
    const BLOCK_SIDE: Pixels = px(20.0);

    /// A window that shows the main window under a square that blocks the
    /// mouse, as a bar with a tooltip does.
    struct BlockedMainWindow {
        /// The main window.
        main: Entity<MainWindow>,
    }

    impl Render for BlockedMainWindow {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let block = div()
                .absolute()
                .top_0()
                .left_0()
                .size(BLOCK_SIDE)
                .block_mouse_except_scroll();
            div().size_full().child(self.main.clone()).child(block)
        }
    }

    /// A click on a part of the main window that blocks the mouse, outside
    /// the log's search field, ends the field's editing.
    #[gpui::test]
    fn a_click_on_a_part_that_blocks_the_mouse_ends_the_log_search(cx: &mut TestAppContext) {
        let (blocked, cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            // No settings file, log or models folder.
            let main = cx.new(|cx| MainWindow::new(settings, Default::default(), window, cx));
            BlockedMainWindow { main }
        });
        let main = blocked.read_with(cx, |blocked, _| blocked.main.clone());
        let status: ServerStatus = serde_json::from_str(STATUS_ANSWER).unwrap();
        main.update(cx, |main, cx| {
            let status = Box::new(status);
            main.take_reading(Reading::Status { at: 0.0, status });
            cx.notify();
        });
        let search = main.read_with(cx, |main, _| main.log.find_search_field().clone());
        cx.update(|window, cx| window.focus(&search.focus_handle(cx)));
        cx.simulate_click(point(BLOCK_SIDE / 2.0, BLOCK_SIDE / 2.0), Modifiers::none());
        let editing = cx.update(|window, cx| search.focus_handle(cx).is_focused(window));
        assert!(!editing, "the search field kept its focus");
    }
}
