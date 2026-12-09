//! The app's window: the header with the app's name, its tabs and the
//! server's state, the chosen tab's view, and the footer with the server's
//! address and the buttons that act on the server.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::rc::Rc;
use std::time::{Duration, Instant};

use eremite_core::view::samples::{Samples, Windows as SampleWindows};
use eremite_core::view::status::Activity;
use futures::StreamExt;
use gpui::{
    AnyElement, ClickEvent, Context, DispatchPhase, Div, FocusHandle, FontWeight, IntoElement,
    MouseDownEvent, ParentElement, Pixels, Render, ScrollHandle, SharedString, Size, Stateful,
    Styled, Subscription, Task, Window, WindowHandle, canvas, div, prelude::*, rgb, rgba,
};

use crate::feed::{
    Reading, ServedModel, ServerStatus, ask_session_text, ask_to_delete_session, ask_to_stop,
    ask_to_unload_session, start_feed,
};
use crate::history;
use crate::library::{self, LibraryView};
use crate::log_view::LogView;
use crate::memory;
#[cfg(target_os = "macos")]
use crate::menu_bar::{MenuBarItem, MenuCommand, MenuState};
use crate::models::{self, ModelsChoice, StateChange, find_chosen_session};
use crate::motion::{ChoiceLook, fade_in, lay_over, show_choice};
use crate::overview;
use crate::scroll_bar::keep_scroll_handle;
use crate::server_card::{
    list_checks, render_card, render_card_button, render_check, render_log_lines,
};
use crate::server_run::{
    Ending, ServerRun, find_server_program, read_last_lines, signal_terminate, start_server,
    stop_starting_child,
};
use crate::settings::{ServerSettings, read_server_settings};
use crate::settings_window::{SettingsWindow, open_settings_window};
use crate::text::{render_message, section_label};
use crate::text_field::{TextField, TextFieldEvent};
use crate::theme;
use crate::tooltip::{hide_tooltip, render_pointer_watch, render_tooltips};
use eremite_core::view::session::SessionText;

/// What the log's search field shows while it is empty.
const LOG_SEARCH_PLACEHOLDER: &str = "Search";
/// The log's last lines that the card of the server's run shows when it
/// shows the log: as many as fill a screen or two of them.
const LOG_TAIL: usize = 200;

/// Returns the colors of a button that toggles, plain and on: white inside a
/// hairline, or in the accent's tint.
pub fn list_toggle_looks() -> (ChoiceLook, ChoiceLook) {
    let picked_ground = lay_over(theme::ACCENT_TINT, theme::GROUND);
    (
        ChoiceLook {
            ground: theme::GROUND,
            outline: lay_over(theme::HAIRLINE, theme::GROUND),
            ink: theme::INK,
        },
        ChoiceLook {
            ground: picked_ground,
            outline: lay_over(theme::ACCENT_OUTLINE, picked_ground),
            ink: theme::ACCENT,
        },
    )
}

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

/// What acting on the server's run does now.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RunAction {
    /// Start the server, which does not run.
    Start,
    /// Stop the server, which runs or starts.
    Stop,
    /// Nothing, while the server stops or the app has not heard from it.
    Wait,
}

impl RunAction {
    /// Returns the action's title: Start server or Stop server.
    fn title(self) -> &'static str {
        match self {
            RunAction::Start => "Start server",
            RunAction::Stop | RunAction::Wait => "Stop server",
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
    /// The number of the feed whose readings the window takes: a feed that
    /// a start with new settings replaced may still send one, which the
    /// window drops.
    feed_number: u64,
    /// The server's settings file, which the Settings window edits, or None
    /// when there is no home folder to find it in.
    settings_path: Option<PathBuf>,
    /// The Settings window, once it opened.
    settings_window: Option<WindowHandle<SettingsWindow>>,
    /// The server's log, which Overview shows.
    log: LogView,
    /// The subscription to the changes of the log's search field.
    _log_search: Subscription,
    /// The Library tab's catalog and which families show their parts.
    library: LibraryView,
    /// What the app knows of the server's run.
    run: ServerRun,
    /// The server's process, while the app started it and it has not ended.
    child: Option<Child>,
    /// The task that sends the server the request to stop, once the app
    /// asked it to stop: a quit waits until it is sent.
    stop_request: Option<Task<()>>,
    /// The subscription that stops the server as the app quits.
    _quit: Subscription,
    /// The server's program, next to the app's.
    program: Option<PathBuf>,
    /// The log file of a server that the app starts.
    log_path: Option<PathBuf>,
    /// Why the app could not start the server, if it could not.
    start_error: Option<String>,
    /// Whether the card of the server's run shows the log's last lines.
    card_log: bool,
    /// The menu bar item, which shows what the window knows of the server
    /// while the window is hidden too. None off the main thread, as in the
    /// tests.
    #[cfg(target_os = "macos")]
    menu_bar: Option<MenuBarItem>,
    /// The task that takes the menu's commands.
    #[cfg(target_os = "macos")]
    _menu_commands: Option<Task<()>>,
    /// The subscription that shows each change of the window in the menu.
    #[cfg(target_os = "macos")]
    _menu_watch: Option<Subscription>,
}

impl MainWindow {
    /// Returns a window view, in `window`, that shows the Overview tab and
    /// reads the status of the server of `settings`, read from the settings
    /// file at `settings_path`, or that shows why the settings could not be
    /// read. A server that the app starts writes its log to `log_path`. The
    /// Library finds the models in `models_folder`, which --models names,
    /// else in the folder that the settings file keeps them under.
    pub fn new(
        settings: Result<ServerSettings, String>,
        (settings_path, log_path, models_folder): (
            Option<PathBuf>,
            Option<PathBuf>,
            Option<PathBuf>,
        ),
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let library = LibraryView::new(models_folder, settings_path.as_deref());
        let search =
            cx.new(|cx| TextField::new("", LOG_SEARCH_PLACEHOLDER, window, cx).searching());
        let log_search = cx.subscribe(&search, |view, _, event, cx| {
            if let TextFieldEvent::Changed(text) = event {
                view.log.search(text);
                cx.notify();
            }
        });
        let quit = cx.on_app_quit(|view: &mut MainWindow, cx| {
            let request = view.stop_server_at_quit(cx);
            async move {
                if let Some(request) = request {
                    request.await;
                }
            }
        });
        let mut view = Self {
            settings_path,
            settings_window: None,
            log: LogView::new(search),
            _log_search: log_search,
            library,
            run: ServerRun::Unknown,
            child: None,
            stop_request: None,
            _quit: quit,
            program: find_server_program(),
            log_path,
            start_error: None,
            card_log: false,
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
            feed_number: 0,
            #[cfg(target_os = "macos")]
            menu_bar: None,
            #[cfg(target_os = "macos")]
            _menu_commands: None,
            #[cfg(target_os = "macos")]
            _menu_watch: None,
        };
        #[cfg(target_os = "macos")]
        view.add_menu_bar_item(window, cx);
        match settings {
            Ok(settings) => view.follow_settings(settings, cx),
            Err(trouble) => view.trouble = Some(trouble),
        }
        view
    }

    /// Reads the status of the server that `settings` give, at their address
    /// and with their key, from a new feed, in place of the feed before.
    fn follow_settings(&mut self, settings: ServerSettings, cx: &mut Context<Self>) {
        self.address = Some(settings.address.clone());
        self.settings = Some(settings.clone());
        // The samples of the feed before came by another clock, of another
        // start; the new feed's log starts afresh too.
        self.samples = None;
        self.feed_number += 1;
        let number = self.feed_number;
        let mut readings = start_feed(settings);
        // The feed before ends once its task, which holds its readings, is
        // dropped here.
        self._feed = Some(cx.spawn(async move |window, cx| {
            while let Some(reading) = readings.next().await {
                let taken = window.update(cx, |window, cx| {
                    window.take_reading(number, reading, cx);
                    cx.notify();
                });
                if taken.is_err() {
                    break;
                }
            }
        }));
    }

    /// Takes one reading of the feed numbered `number`: keeps the server's
    /// status and adds its sample, or keeps why there was none. A reading of
    /// a feed that a newer one replaced is dropped.
    fn take_reading(&mut self, number: u64, reading: Reading, cx: &mut Context<Self>) {
        if number != self.feed_number {
            return;
        }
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
                self.run = self.run.answer();
                self.reap_server();
            }
            Reading::Log {
                lines,
                kept,
                restarted,
            } => self.log.take(lines, kept, restarted),
            // Nothing listens: the server does not run, which the run's card
            // shows; another failure is trouble.
            Reading::Unreachable(failure) if failure.refused => {
                let ended = self.reap_server();
                self.status = None;
                self.trouble = None;
                // A stopping server that the app started may still save its
                // states, with their folder locked, after its port closed:
                // the stop ends, and a restart starts the new server, once
                // its process has ended.
                if matches!(self.run, ServerRun::Stopping { .. }) && self.child.is_some() {
                    return;
                }
                let before = self.run;
                self.run = before.refuse(ended, Instant::now());
                if matches!(before, ServerRun::Stopping { then_start: true }) {
                    self.start_server(cx);
                }
            }
            Reading::Unreachable(failure) => self.trouble = Some(failure.reason),
        }
    }

    /// Puts the menu bar item in the menu bar, when the app runs on the main
    /// thread: its commands act in `window`, and each change of the view
    /// shows in its menu.
    #[cfg(target_os = "macos")]
    fn add_menu_bar_item(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(marker) = objc2::MainThreadMarker::new() else {
            return;
        };
        let (sender, mut commands) = futures::channel::mpsc::unbounded();
        let mut item = MenuBarItem::create(sender, marker);
        item.show_state(&self.describe_menu_state());
        self.menu_bar = Some(item);
        self._menu_commands = Some(cx.spawn_in(window, async move |view, cx| {
            while let Some(command) = commands.next().await {
                let followed = view.update_in(cx, |view, window, cx| {
                    view.follow_menu_command(command, window, cx);
                });
                if followed.is_err() {
                    break;
                }
            }
        }));
        self._menu_watch = Some(cx.observe_self(|view, _| view.show_menu_state()));
    }

    /// Shows in the menu bar item's menu what the window knows now.
    #[cfg(target_os = "macos")]
    fn show_menu_state(&mut self) {
        let state = self.describe_menu_state();
        if let Some(item) = &mut self.menu_bar {
            item.show_state(&state);
        }
    }

    /// Returns what the menu bar item's menu shows: the server's state as the
    /// header says it, the GPU memory in use as Overview's tile gives it while
    /// the server answers, and the run's row as the footer's button.
    #[cfg(target_os = "macos")]
    fn describe_menu_state(&self) -> MenuState {
        let (_, state, detail) = self.describe_server_state();
        let memory = self
            .status
            .as_ref()
            .filter(|_| self.trouble.is_none())
            .and_then(|status| status.models.first())
            .map(|model| overview::format_gpu_memory(&model.status.engine_counters.memory));
        let run = self.find_run_action();
        MenuState {
            state: state.to_string(),
            detail,
            memory,
            run_title: run.title(),
            run_acts: run != RunAction::Wait,
        }
    }

    /// Does what a click on the menu bar item's menu asks, in `window`.
    #[cfg(target_os = "macos")]
    fn follow_menu_command(
        &mut self,
        command: MenuCommand,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match command {
            MenuCommand::OpenWindow => show_window(window, cx),
            MenuCommand::OpenMemory => {
                self.choose_tab(Tab::Memory, cx);
                show_window(window, cx);
            }
            MenuCommand::ActOnRun => self.act_on_run(cx),
            MenuCommand::OpenSettings => {
                self.open_settings(cx);
                cx.activate(true);
            }
            MenuCommand::Quit => cx.quit(),
        }
        cx.notify();
    }

    /// Shows the tab `tab`, as a click on it does: the Library's cards settle
    /// when another tab shows, and the Library reads the disk again each time
    /// it shows.
    fn choose_tab(&mut self, tab: Tab, cx: &mut Context<Self>) {
        if self.tab != tab {
            self.library.settle_cards();
        }
        self.tab = tab;
        if tab == Tab::Library {
            self.library.read_disk();
        }
        hide_tooltip(cx);
        cx.notify();
    }

    /// Learns whether the server that the app started ended, and returns how
    /// it ended if it did.
    fn reap_server(&mut self) -> Option<Ending> {
        let ended = match self.child.as_mut()?.try_wait() {
            Ok(Some(status)) => Some(Ending::of(status)),
            Ok(None) => return None,
            Err(_) => None,
        };
        self.child = None;
        ended
    }

    /// Starts the server's program with the settings file, its log going to
    /// the log file. The window reads the settings file again first, as the
    /// server does at its start, and follows the address and key that it
    /// gives now. The run starts, or fails when the settings file cannot be
    /// read or the program cannot start.
    fn start_server(&mut self, cx: &mut Context<Self>) {
        self.card_log = false;
        let (Some(program), Some(settings), Some(log)) = (
            self.program.clone(),
            self.settings_path.clone(),
            self.log_path.clone(),
        ) else {
            self.start_error = Some("no server program, settings file or log file".into());
            self.run = ServerRun::Failed {
                after: Duration::ZERO,
                ending: Ending::NotStarted,
            };
            return;
        };
        match read_server_settings(&settings) {
            Ok(now) if self.settings.as_ref() != Some(&now) => self.follow_settings(now, cx),
            Ok(_) => {}
            Err(why) => {
                self.start_error = Some(why);
                self.run = ServerRun::Failed {
                    after: Duration::ZERO,
                    ending: Ending::NotStarted,
                };
                return;
            }
        }
        match start_server(&program, &settings, &log) {
            Ok(child) => {
                self.child = Some(child);
                self.start_error = None;
                self.run = ServerRun::Starting {
                    since: Instant::now(),
                };
            }
            Err(why) => {
                self.start_error = Some(why);
                self.run = ServerRun::Failed {
                    after: Duration::ZERO,
                    ending: Ending::NotStarted,
                };
            }
        }
    }

    /// Asks the server to stop, and to start again after when `then_start`.
    /// A server that the app started and that has not answered yet receives
    /// SIGTERM first (falling back to SIGKILL after a short grace period), and
    /// the run stops. If the HTTP stop request fails for a server the app
    /// started, the app falls back to SIGTERM on that child.
    fn stop_server(&mut self, then_start: bool, cx: &mut Context<Self>) {
        if matches!(self.run, ServerRun::Starting { .. }) {
            if let Some(child) = self.child.take() {
                stop_starting_child(child);
            }
            self.run = self.run.stop(then_start);
            cx.notify();
            return;
        }
        let child_pid = self.child.as_ref().map(Child::id);
        let Some(settings) = self.settings.clone() else {
            if let Some(pid) = child_pid {
                signal_terminate(pid);
            }
            return;
        };
        self.run = self.run.stop(then_start);
        self.stop_request = Some(cx.background_spawn(async move {
            if ask_to_stop(&settings).is_err()
                && let Some(pid) = child_pid
            {
                signal_terminate(pid);
            }
        }));
        cx.notify();
    }

    /// Stops the server as the app quits, while the window shows it serving or
    /// starting, or whenever the app still owns a spawned server child.
    /// Returns the task that sends the stop request, which the app waits on
    /// before it ends; the app does not wait for the server to finish saving
    /// its states.
    fn stop_server_at_quit(&mut self, cx: &mut Context<Self>) -> Option<Task<()>> {
        if matches!(self.find_run_action(), RunAction::Stop) {
            self.stop_server(false, cx);
        } else if let Some(pid) = self.child.as_ref().map(Child::id)
            && self.stop_request.is_none()
        {
            if let Some(settings) = self.settings.clone() {
                self.stop_request = Some(cx.background_spawn(async move {
                    if ask_to_stop(&settings).is_err() {
                        signal_terminate(pid);
                    }
                }));
            } else {
                signal_terminate(pid);
            }
        }
        self.stop_request.take()
    }

    /// Returns what acting on the server's run does now: start the server
    /// while it does not run, stop it while it runs or starts, and nothing
    /// while it stops or the app has not heard from it.
    fn find_run_action(&self) -> RunAction {
        match self.run {
            ServerRun::Stopped | ServerRun::Failed { .. } => RunAction::Start,
            ServerRun::Serving | ServerRun::Starting { .. } => RunAction::Stop,
            ServerRun::Unknown | ServerRun::Stopping { .. } => RunAction::Wait,
        }
    }

    /// Starts the server while it does not run, and stops it while it runs or
    /// starts.
    fn act_on_run(&mut self, cx: &mut Context<Self>) {
        match self.find_run_action() {
            RunAction::Start => {
                self.start_server(cx);
                cx.notify();
            }
            RunAction::Stop => self.stop_server(false, cx),
            RunAction::Wait => {}
        }
    }

    /// Starts the server again, as the Settings window's Restart asks: stops
    /// it first when it runs, and starts it when it does not.
    pub fn restart_server(&mut self, cx: &mut Context<Self>) {
        match self.run {
            ServerRun::Serving => self.stop_server(true, cx),
            ServerRun::Stopped | ServerRun::Failed { .. } => {
                self.start_server(cx);
                cx.notify();
            }
            ServerRun::Unknown | ServerRun::Starting { .. } | ServerRun::Stopping { .. } => {}
        }
    }

    /// Returns the folder under which the catalog's models lie, as the
    /// Library found it, if it found one.
    pub fn find_models_folder(&self) -> Option<PathBuf> {
        self.library.folder().map(Path::to_path_buf)
    }

    /// Returns the models that the server serves, as its latest status gives
    /// them; none before the server answered.
    pub fn list_served_models(&self) -> &[ServedModel] {
        self.status
            .as_ref()
            .map_or(&[], |status| status.models.as_slice())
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

    /// Asks the server for the change to a session's state that the session
    /// panel asked for, if it asked: to delete the state, or to unload it to
    /// the SSD.
    fn send_asked_state_change(&mut self, cx: &mut Context<Self>) {
        let Some((number, change)) = self.models.change_asked.take() else {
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
            // A change that fails leaves the session in the tree, which shows
            // it.
            let _ = match change {
                StateChange::Delete => ask_to_delete_session(&settings, &id, number),
                StateChange::Unload => ask_to_unload_session(&settings, &id, number),
            };
        })
        .detach();
    }

    /// Returns what the header says of the server: the color of its dot, its
    /// state, and what it adds, such as how many requests run and wait.
    fn describe_server_state(&self) -> (u32, &'static str, String) {
        match (self.run, &self.status, &self.trouble) {
            (_, _, Some(_)) => (theme::INK_TERTIARY, "Not reachable", String::new()),
            (ServerRun::Stopping { .. }, _, None) => (theme::STARTING, "Stopping", String::new()),
            (_, Some(status), None) => (
                theme::ACCENT,
                "Serving",
                format!(
                    "{} running · {} waiting",
                    status.count_requests(Activity::Waiting, false),
                    status.count_requests(Activity::Waiting, true)
                ),
            ),
            (ServerRun::Starting { since }, None, None) => (
                theme::STARTING,
                "Starting",
                format!("{} s", since.elapsed().as_secs()),
            ),
            (ServerRun::Stopped, None, None) => (theme::INK_TERTIARY, "Stopped", String::new()),
            (ServerRun::Failed { .. }, None, None) => {
                (theme::DANGER, "Ended with an error", String::new())
            }
            (ServerRun::Unknown | ServerRun::Serving, None, None) => {
                (theme::INK_TERTIARY, "Connecting", String::new())
            }
        }
    }

    /// Returns what the header's right side says of the server: whether it
    /// serves, and how many requests run and wait.
    fn render_server_state(&self) -> impl IntoElement {
        let (dot, state, detail) = self.describe_server_state();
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
                        this.choose_tab(tab, cx);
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
    fn render_view(&self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let answered = match (&self.trouble, &self.status, &self.samples) {
            (None, Some(status), Some(samples)) => Some((status, samples)),
            _ => None,
        };
        match (self.tab, answered) {
            // The Library reads the catalog and the disk, so it shows whether
            // or not the server runs.
            (Tab::Library, _) => return library::render_library(&self.library, find_library, cx),
            (Tab::Overview, Some((status, samples))) => {
                return overview::render_overview(status, samples, (&self.log, find_log), cx);
            }
            (Tab::Memory, Some((status, _))) => {
                let view = cx.entity_id();
                return memory::render_memory(status, &self.memory_map_size, view, window);
            }
            (Tab::History, Some((status, samples))) => {
                return history::render_history(status, samples, cx);
            }
            (Tab::Models, Some((status, samples))) => {
                let model = status.models.get(self.models.model).map(|model| &model.id);
                let text = self
                    .session_text
                    .as_ref()
                    .filter(|(id, _)| Some(id) == model)
                    .map(|(_, text)| text);
                return models::render_models(
                    (status, samples),
                    (self.models, find_models_choice),
                    (text, &self.session_scroll),
                    &self.chips_scroll,
                    (window, cx),
                );
            }
            (_, None) => {}
        }
        // Without its settings, the window cannot ask the server: the card
        // says what a start needs.
        if (self.trouble.is_none() || self.settings.is_none())
            && let Some(card) = self.render_run_card(cx)
        {
            return card;
        }
        let text = match &self.trouble {
            Some(trouble) => format!("The server gives no status: {trouble}"),
            None => "Waiting for the server's first answer".to_string(),
        };
        render_message(text)
    }

    /// Returns the card of the server's run while the server does not
    /// answer: ready to start, starting, or ended with an error. Ready to
    /// start too while the window has no settings to ask the server with.
    /// None while it serves, stops, or the app has not heard from it yet.
    fn render_run_card(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let read_log = |count| {
            self.log_path
                .as_deref()
                .map_or_else(Vec::new, |path| read_last_lines(path, count))
        };
        let settings = render_card_button("card-settings", "Settings", false)
            .on_click(cx.listener(|view, _: &ClickEvent, _, cx| view.open_settings(cx)));
        let log_button = show_choice(
            render_card_button("card-log", "Log", false).on_click(cx.listener(
                |view, _: &ClickEvent, _, cx| {
                    view.card_log = !view.card_log;
                    cx.notify();
                },
            )),
            "card-log-shown",
            self.card_log,
            list_toggle_looks(),
        );
        let buttons =
            |buttons: Vec<AnyElement>| div().flex().items_center().gap_2().children(buttons);
        let mut body: Vec<AnyElement> = Vec::new();
        let ready = match self.run {
            ServerRun::Stopped => true,
            ServerRun::Unknown => self.settings.is_none(),
            _ => false,
        };
        match self.run {
            _ if ready => {
                body.push(section_label("Ready to start").into_any_element());
                let checks = list_checks(self.program.as_deref(), self.settings_path.as_deref());
                body.extend(
                    checks
                        .iter()
                        .map(|check| render_check(check).into_any_element()),
                );
                let start = render_card_button("card-start", "Start", true).on_click(cx.listener(
                    |view, _: &ClickEvent, _, cx| {
                        view.start_server(cx);
                        cx.notify();
                    },
                ));
                let quit = render_card_button("card-quit", "Quit eremite", false)
                    .on_click(cx.listener(|_, _: &ClickEvent, _, cx| cx.quit()));
                body.push(
                    buttons(vec![
                        start.into_any_element(),
                        settings.into_any_element(),
                        div().flex_1().into_any_element(),
                        quit.into_any_element(),
                    ])
                    .into_any_element(),
                );
            }
            ServerRun::Starting { since } => {
                body.push(
                    div()
                        .text_size(theme::NAME_SIZE)
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(SharedString::from(format!(
                            "Starting · {} s",
                            since.elapsed().as_secs()
                        )))
                        .into_any_element(),
                );
                let scroll = keep_scroll_handle("start-log", cx);
                let lines = read_log(if self.card_log { LOG_TAIL } else { 1 });
                body.push(render_log_lines(&lines, &scroll).into_any_element());
                let stop = render_card_button("card-stop", "Stop", false).on_click(
                    cx.listener(|view, _: &ClickEvent, _, cx| view.stop_server(false, cx)),
                );
                body.push(buttons(vec![stop.into_any_element(), log_button]).into_any_element());
            }
            ServerRun::Failed { after, ending } => {
                body.push(
                    div()
                        .text_size(theme::NAME_SIZE)
                        .font_weight(FontWeight::SEMIBOLD)
                        .child("Ended with an error")
                        .into_any_element(),
                );
                body.push(
                    div()
                        .text_color(rgb(theme::INK_SECONDARY))
                        .child(SharedString::from(format!(
                            "The server ended {} s after its start, {}.",
                            after.as_secs(),
                            ending.describe()
                        )))
                        .into_any_element(),
                );
                let lines = match &self.start_error {
                    Some(why) => vec![why.clone()],
                    None => read_log(if self.card_log { LOG_TAIL } else { 1 }),
                };
                let scroll = keep_scroll_handle("start-log", cx);
                body.push(render_log_lines(&lines, &scroll).into_any_element());
                let again = render_card_button("card-start", "Start again", true).on_click(
                    cx.listener(|view, _: &ClickEvent, _, cx| {
                        view.start_server(cx);
                        cx.notify();
                    }),
                );
                body.push(
                    buttons(vec![
                        again.into_any_element(),
                        log_button,
                        settings.into_any_element(),
                    ])
                    .into_any_element(),
                );
            }
            ServerRun::Unknown
            | ServerRun::Serving
            | ServerRun::Stopped
            | ServerRun::Stopping { .. } => return None,
        }
        Some(render_card(body))
    }

    /// Brings the Settings window forward, or opens it on the settings file.
    pub fn open_settings(&mut self, cx: &mut Context<Self>) {
        if let Some(handle) = self.settings_window
            && handle
                .update(cx, |_, window, _| window.activate_window())
                .is_ok()
        {
            return;
        }
        if let Some(path) = self.settings_path.clone() {
            self.settings_window = open_settings_window(path, cx.entity().downgrade(), cx);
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
            .child(self.render_run_button(cx))
    }

    /// Returns the footer's button that acts on the server's run: Start
    /// server while it does not run, Stop server while it runs or starts, and
    /// a dimmed Stop server while it stops or the app has not heard from it.
    fn render_run_button(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let action = self.find_run_action();
        let (ink, outline) = match action {
            RunAction::Start => (theme::ACCENT, theme::ACCENT_OUTLINE),
            RunAction::Stop | RunAction::Wait => (theme::DANGER, theme::DANGER_OUTLINE),
        };
        let button = footer_button("run", action.title(), ink, outline);
        match action {
            RunAction::Wait => button.opacity(theme::DISABLED_OPACITY),
            RunAction::Start | RunAction::Stop => {
                button.on_click(cx.listener(|view, _: &ClickEvent, _, cx| view.act_on_run(cx)))
            }
        }
    }
}

/// Shows `window`, which its close button may have hidden, in front, with
/// the app active.
#[cfg(target_os = "macos")]
fn show_window(window: &mut Window, cx: &mut gpui::App) {
    window.activate_window();
    cx.activate(true);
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

/// Returns what the Models tab chose, in `window`.
fn find_models_choice(window: &mut MainWindow) -> &mut ModelsChoice {
    &mut window.models
}

/// Returns the log of `window`, which Overview's chips change.
fn find_log(window: &mut MainWindow) -> &mut LogView {
    &mut window.log
}

/// Returns the Library tab's state in `window`, which its clicks change.
fn find_library(window: &mut MainWindow) -> &mut LibraryView {
    &mut window.library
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
        self.send_asked_state_change(cx);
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
            .children(render_tooltips(window, cx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Entity, Focusable, Modifiers, TestAppContext, VisualTestContext, point, px};
    use std::io::{BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::{Command, Stdio};

    /// The status of the tests' server: one chat model, with no requests.
    const STATUS_ANSWER: &str = r#"{
        "object": "server.status", "started": 1700000000,
        "windows": {"now": 5, "recent": 60, "history": 60}, "sample_seconds": 0.5,
        "control": {"state": "running"},
        "models": [{"id": "first", "kind": "chat", "folder": "/m/first",
            "status": {"loaded": true, "requests": []}}]
    }"#;

    /// The status of a server with one chat model, whose GPU memory is 48 GiB
    /// in use of a 96 GiB limit.
    #[cfg(target_os = "macos")]
    const MEMORY_ANSWER: &str = r#"{
        "object": "server.status", "started": 1700000000,
        "windows": {"now": 5, "recent": 60, "history": 60}, "sample_seconds": 0.5,
        "control": {"state": "running"},
        "models": [{"id": "first", "kind": "chat", "folder": "/m/first",
            "status": {"loaded": true, "requests": [], "engine_counters": {"memory":
                {"gpu_in_use": 51539607552, "gpu_limit": 103079215104}}}}]
    }"#;

    /// A window that cannot read its settings file shows the card of what a
    /// start needs. A start reads the file again and follows the address that
    /// it gives now, from a new feed; a reading of the feed before is dropped.
    #[gpui::test]
    fn a_start_reads_the_settings_file_again(cx: &mut TestAppContext) {
        let folder = std::env::temp_dir().join(format!(
            "eremite-start-settings-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("server.json");
        let log = folder.join("server.log");
        let (main, cx) = cx.add_window_view(|window, cx| {
            let settings = read_server_settings(&path);
            let mut main = MainWindow::new(settings, Default::default(), window, cx);
            main.settings_path = Some(path.clone());
            main.log_path = Some(log.clone());
            main
        });
        let card = main.update(cx, |main, cx| main.render_run_card(cx).is_some());
        let key = folder.join("api-key");
        std::fs::write(&key, "a-key-of-twenty-chars\n").unwrap();
        let text = format!(r#"{{"port": 1, "api_key_file": "{}"}}"#, key.display());
        std::fs::write(&path, text).unwrap();
        main.update(cx, |main, cx| main.start_server(cx));
        let followed = main.read_with(cx, |main, _| (main.address.clone(), main.feed_number));
        let status: ServerStatus = serde_json::from_str(STATUS_ANSWER).unwrap();
        let stale = main.update(cx, |main, cx| {
            let reading = Reading::Status {
                at: 0.0,
                status: Box::new(status),
            };
            main.take_reading(main.feed_number - 1, reading, cx);
            main.status.is_some()
        });
        // a restart whose stop finds the settings file changed follows it
        // too, and its samples start afresh
        let moved = format!(r#"{{"port": 2, "api_key_file": "{}"}}"#, key.display());
        std::fs::write(&path, moved).unwrap();
        let status: ServerStatus = serde_json::from_str(STATUS_ANSWER).unwrap();
        let restarted = main.update(cx, |main, cx| {
            let reading = Reading::Status {
                at: 0.0,
                status: Box::new(status),
            };
            main.take_reading(main.feed_number, reading, cx);
            let sampled = main.samples.is_some();
            main.run = ServerRun::Stopping { then_start: true };
            let refused = crate::feed::Failure {
                reason: "nothing listens".into(),
                refused: true,
            };
            main.take_reading(main.feed_number, Reading::Unreachable(refused), cx);
            let followed = (main.address.clone(), main.feed_number);
            (sampled, followed, main.samples.is_none())
        });
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(
            card,
            "the card shows while the settings file cannot be read"
        );
        assert_eq!(followed, (Some("127.0.0.1:1".to_string()), 1));
        assert!(!stale, "a reading of the feed before is dropped");
        let moved = (Some("127.0.0.1:2".to_string()), 2);
        assert_eq!(restarted, (true, moved, true));
    }

    /// Returns a main window that read MEMORY_ANSWER, with no settings file,
    /// log or models folder.
    #[cfg(target_os = "macos")]
    fn open_memory_window(cx: &mut TestAppContext) -> (Entity<MainWindow>, &mut VisualTestContext) {
        let (main, cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            MainWindow::new(settings, Default::default(), window, cx)
        });
        let status: ServerStatus = serde_json::from_str(MEMORY_ANSWER).unwrap();
        main.update(cx, |main, cx| {
            let status = Box::new(status);
            let number = main.feed_number;
            main.take_reading(number, Reading::Status { at: 0.0, status }, cx);
        });
        (main, cx)
    }

    /// The menu bar item's menu says what the header says of the server, gives
    /// the GPU memory in use as Overview's tile does, and stops the server
    /// that serves.
    #[cfg(target_os = "macos")]
    #[gpui::test]
    fn the_menu_shows_the_server_and_its_memory(cx: &mut TestAppContext) {
        let (main, cx) = open_memory_window(cx);
        let state = main.read_with(cx, |main, _| main.describe_menu_state());
        assert_eq!(
            state,
            MenuState {
                state: "Serving".into(),
                detail: "0 running · 0 waiting".into(),
                memory: Some("48.0 of 96.0 GiB".into()),
                run_title: "Stop server",
                run_acts: true,
            }
        );
    }

    /// A click on the menu's GPU memory shows the window's Memory tab.
    #[cfg(target_os = "macos")]
    #[gpui::test]
    fn a_menu_click_on_the_memory_shows_its_tab(cx: &mut TestAppContext) {
        let (main, cx) = open_memory_window(cx);
        main.update_in(cx, |main, window, cx| {
            main.follow_menu_command(MenuCommand::OpenMemory, window, cx);
        });
        let tab = main.read_with(cx, |main, _| main.tab.name());
        assert_eq!(tab, "Memory");
    }

    /// A click on the main window outside the log's search field ends the
    /// field's editing.
    #[gpui::test]
    fn a_click_elsewhere_ends_the_log_search(cx: &mut TestAppContext) {
        let (main, cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            MainWindow::new(settings, (None, None, None), window, cx)
        });
        let status: ServerStatus = serde_json::from_str(STATUS_ANSWER).unwrap();
        main.update(cx, |main, cx| {
            let status = Box::new(status);
            let number = main.feed_number;
            main.take_reading(number, Reading::Status { at: 0.0, status }, cx);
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
            let number = main.feed_number;
            main.take_reading(number, Reading::Status { at: 0.0, status }, cx);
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
            let number = main.feed_number;
            main.take_reading(number, Reading::Status { at: 0.0, status }, cx);
            cx.notify();
        });
        let search = main.read_with(cx, |main, _| main.log.find_search_field().clone());
        cx.update(|window, cx| window.focus(&search.focus_handle(cx)));
        cx.simulate_click(point(BLOCK_SIDE / 2.0, BLOCK_SIDE / 2.0), Modifiers::none());
        let editing = cx.update(|window, cx| search.focus_handle(cx).is_focused(window));
        assert!(!editing, "the search field kept its focus");
    }

    /// The head that ends the stand-in server's listening.
    const END_MARK: &str = "END\r\n\r\n";

    /// Answers each request to `listener` at once with 202 and no body, as the
    /// server answers a stop, and returns the requests' heads, until a head
    /// starts as END_MARK does.
    fn listen_until_end(listener: TcpListener) -> Vec<String> {
        let mut heads = Vec::new();
        for stream in listener.incoming() {
            let mut stream = stream.expect("a connection");
            let mut head = String::new();
            {
                let mut reader = BufReader::new(&stream);
                // The head ends at its first empty line.
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    head.push_str(&line);
                }
            }
            if END_MARK.starts_with(head.as_str()) && !head.is_empty() {
                break;
            }
            let answer = "HTTP/1.1 202 Accepted\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            let _ = stream.write_all(answer.as_bytes());
            heads.push(head);
        }
        heads
    }

    /// Quit stops the server that the window shows serving, as Stop server
    /// does: the app asks it to stop, with its key, before the app ends.
    #[gpui::test]
    fn quit_asks_the_serving_server_to_stop(cx: &mut TestAppContext) {
        let folder = std::env::temp_dir().join(format!("eremite-quit-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let key = folder.join("api-key");
        std::fs::write(&key, "a-key-of-twenty-chars\n").unwrap();
        let path = folder.join("server.json");
        let text = format!(r#"{{"port": {port}, "api_key_file": "{}"}}"#, key.display());
        std::fs::write(&path, text).unwrap();
        let settings = read_server_settings(&path).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        // A stand-in for the server, at the settings' address.
        let stand_in = std::thread::spawn(move || listen_until_end(listener));
        // The window reads no status, so that only the app's stop reaches the
        // stand-in.
        let (main, window_cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the window reads no status"));
            MainWindow::new(settings, Default::default(), window, cx)
        });
        main.update(window_cx, |main, _| {
            main.settings = Some(settings);
            main.run = ServerRun::Serving;
        });
        // The test's own context quits: in GPUI 0.2.2, a quit from the
        // window's context ends the test process at SIGSEGV.
        cx.quit();
        let mut end = TcpStream::connect(("127.0.0.1", port)).unwrap();
        end.write_all(END_MARK.as_bytes()).unwrap();
        let heads = stand_in.join().unwrap();
        let stop = heads
            .iter()
            .find(|head| head.starts_with("POST /v1/control/stop "))
            .expect("the app asked the server to stop");
        assert!(
            stop.to_lowercase()
                .contains("authorization: bearer a-key-of-twenty-chars"),
            "the stop came without the key: {stop}"
        );
    }

    /// A restart starts the new server only once the server that the app
    /// started has ended: until then, the run keeps stopping, though nothing
    /// answers at its address, since the old server may still save its
    /// states.
    #[gpui::test]
    fn a_restart_waits_for_the_old_server_to_end(cx: &mut TestAppContext) {
        // A stand-in for the old server: cat, which waits for its input until
        // the input ends.
        let child = Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("cat starts");
        let (main, cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            MainWindow::new(settings, Default::default(), window, cx)
        });
        // A reading that nothing answers at the server's address.
        let refused = || {
            Reading::Unreachable(crate::feed::Failure {
                reason: "nothing listens".into(),
                refused: true,
            })
        };
        let restarting = ServerRun::Stopping { then_start: true };
        let waited = main.update(cx, |main, cx| {
            main.child = Some(child);
            main.run = restarting;
            main.take_reading(main.feed_number, refused(), cx);
            main.run
        });
        assert_eq!(waited, restarting, "the old server still runs");
        let started = main.update(cx, |main, cx| {
            let mut old = main.child.take().expect("the old server");
            drop(old.stdin.take());
            let _ = old.wait();
            main.child = Some(old);
            main.take_reading(main.feed_number, refused(), cx);
            main.run
        });
        assert_ne!(started, restarting, "the old server ended");
    }

    /// A stop of a server that the app started ends once its process has
    /// ended, so that a start does not come while the old server may still
    /// save its states.
    #[gpui::test]
    fn a_stop_ends_once_the_old_server_has_ended(cx: &mut TestAppContext) {
        let mut child = Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("cat starts");
        let input = child.stdin.take();
        let (main, cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            MainWindow::new(settings, Default::default(), window, cx)
        });
        let refused = crate::feed::Failure {
            reason: "nothing listens".into(),
            refused: true,
        };
        let stopping = ServerRun::Stopping { then_start: false };
        let waited = main.update(cx, |main, cx| {
            main.child = Some(child);
            main.run = stopping;
            main.take_reading(main.feed_number, Reading::Unreachable(refused.clone()), cx);
            main.run
        });
        assert_eq!(waited, stopping, "the old server still runs");
        drop(input);
        let stopped = main.update(cx, |main, cx| {
            if let Some(old) = main.child.as_mut() {
                let _ = old.wait();
            }
            main.take_reading(main.feed_number, Reading::Unreachable(refused), cx);
            main.run
        });
        assert_eq!(stopped, ServerRun::Stopped);
    }

    /// Quit ends a server that the app started and that has not answered yet,
    /// as Stop server does.
    #[gpui::test]
    fn quit_ends_a_starting_server(cx: &mut TestAppContext) {
        // A stand-in for a starting server: cat, which waits for its input
        // until the input ends.
        let child = Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("cat starts");
        let id = child.id().to_string();
        let (main, window_cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            MainWindow::new(settings, Default::default(), window, cx)
        });
        main.update(window_cx, |main, _| {
            main.child = Some(child);
            main.run = ServerRun::Starting {
                since: Instant::now(),
            };
        });
        // The test's own context quits, as above.
        cx.quit();
        // kill -0 finds a process until it ended and was reaped.
        let found = Command::new("kill")
            .args(["-0", &id])
            .stderr(Stdio::null())
            .status()
            .expect("kill runs")
            .success();
        assert!(!found, "the starting server still runs");
    }

    /// Quit signals a spawned server with SIGTERM when the HTTP stop endpoint
    /// is unreachable so the server does not remain detached.
    #[gpui::test]
    fn quit_signals_spawned_server_when_http_stop_is_unreachable(cx: &mut TestAppContext) {
        let mut child = Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("cat starts");
        let _input = child.stdin.take();
        let pid = child.id();
        let (main, window_cx) = cx.add_window_view(|window, cx| {
            let settings = Err(String::from("the test runs no server"));
            MainWindow::new(settings, Default::default(), window, cx)
        });
        main.update(window_cx, |main, _| {
            main.child = Some(child);
            main.settings = Some(ServerSettings {
                base_url: "http://127.0.0.1:1".into(),
                address: "127.0.0.1:1".into(),
                key: None,
                request_timeout: Duration::from_secs(1),
                history_window: 60.0,
            });
            main.run = ServerRun::Serving;
        });
        cx.quit();
        // Reap the child if it exited, giving SIGTERM a brief moment to land.
        let mut exited = false;
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline {
            let ended = main.update(cx, |main, _| {
                main.child
                    .as_mut()
                    .and_then(|c| c.try_wait().ok().flatten())
                    .is_some()
            });
            if ended {
                exited = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        if !exited {
            let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
            main.update(cx, |main, _| {
                if let Some(c) = main.child.as_mut() {
                    let _ = c.wait();
                }
            });
        }
        assert!(
            exited,
            "spawned server must be terminated when HTTP stop fails"
        );
    }
}
