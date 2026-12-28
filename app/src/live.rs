//! Status subscription and lifecycle of the server paired with this window.
use super::*;
use eremite_app::{
    connection::{self, ServerSettings},
    feed::{self, Reading},
    preflight,
    server_run::{self, Ending, ServerRun},
};
use futures::StreamExt;
use std::process::Child;

/// Files and connection state for one running app, never used by the fixture gallery.
pub(super) struct Live {
    /// File chosen at startup.
    pub path: PathBuf,
    /// File receiving output from the server started by this window.
    pub log: PathBuf,
    /// Endpoint currently being polled, independent of pending edits.
    pub settings: Option<ServerSettings>,
    /// Only a process started by this instance may receive a fallback signal.
    child: Option<Child>,
    /// Keep the stop request alive through app termination.
    stopping: Option<gpui::Task<()>>,
    /// Replacing the subscription disconnects the prior endpoint.
    subscription: Option<gpui::Task<()>>,
    /// Process lifecycle, distinct from the availability of the last response.
    pub run: ServerRun,
    /// Last connection or startup failure, without request credentials.
    pub problem: Option<String>,
    /// Current measurements and retained history.
    pub monitor: monitor::Monitor,
    /// User requested the tail of the local startup log.
    pub show_log: bool,
    /// Startup checks are collected outside the paint loop.
    checks: Vec<preflight::Check>,
    /// Lifecycle callbacks tied to this window.
    pub hooks: Vec<gpui::Subscription>,
    /// Native status item, retained while the window is hidden.
    #[cfg(target_os = "macos")]
    pub menu: Option<eremite_app::menu_bar::MenuBarItem>,
}
impl Live {
    /// Load the requested settings. Only initialize files on a default first launch.
    pub fn open(args: &[String]) -> Result<Self, String> {
        let path = connection::find_settings_path(args).ok_or("Missing --config path or HOME")?;
        let log = server_run::find_log_path(args).ok_or("Missing --log path or HOME")?;
        if !connection::names_settings_file(args) {
            connection::make_first_settings(&path)?;
        }
        Ok(Self::unconnected(path, log))
    }
    /// Construct a feed owner before subscribing or opening any file.
    pub(super) fn unconnected(path: PathBuf, log: PathBuf) -> Self {
        Self {
            path,
            log,
            settings: None,
            child: None,
            stopping: None,
            subscription: None,
            run: ServerRun::Unknown,
            problem: None,
            monitor: Default::default(),
            show_log: false,
            checks: Vec::new(),
            hooks: vec![],
            #[cfg(target_os = "macos")]
            menu: None,
        }
    }
    /// Server responses never use the address or key from an unsaved editor.
    pub fn address(&self) -> &str {
        self.settings.as_ref().map_or("", |s| &s.address)
    }
    /// Refresh preflight after a successful edit or a change of directory.
    pub fn refresh_checks(&mut self) {
        self.checks = preflight::list_checks(
            server_run::find_server_program().as_deref(),
            Some(&self.path),
        );
    }
    /// Whether this window still owns a server process, even after a lost connection.
    pub fn owns_child(&self) -> bool {
        self.child.is_some()
    }
    /// Text shared by the status tooltip, startup view and native menu.
    pub fn label(&self) -> &'static str {
        match self.run {
            ServerRun::Stopping { .. } => "Stopping",
            ServerRun::Starting { .. } => "Starting",
            ServerRun::Failed { .. } => "Startup failed",
            _ if self.problem.is_some() => "Not reachable",
            ServerRun::Unknown => "Connecting",
            ServerRun::Stopped => "Stopped",
            ServerRun::Serving => match self.monitor.status.control.state.as_str() {
                "yielding" => "Yielding",
                "yielded" => "Yielded",
                "resuming" => "Resuming",
                _ => "Serving",
            },
        }
    }
    /// The same lifecycle action is offered by the menu and header.
    pub fn action(&self) -> &'static str {
        match self.run {
            ServerRun::Stopping { .. } => "Stopping…",
            ServerRun::Starting { .. } | ServerRun::Serving => "Stop server",
            ServerRun::Unknown if self.problem.is_none() => "Connecting…",
            ServerRun::Unknown => "Reconnect",
            _ => "Start server",
        }
    }
    /// Start a single poller and discard data from a previous server.
    fn follow(&mut self, settings: ServerSettings, cx: &mut Context<Desktop>) {
        let mut events = feed::start_feed(settings.clone());
        self.settings = Some(settings);
        self.monitor = Default::default();
        self.problem = None;
        self.subscription = Some(cx.spawn(async move |weak, cx| {
            while let Some(event) = events.next().await {
                if weak
                    .update(cx, |ui, cx| {
                        ui.receive(event, cx);
                        cx.notify();
                    })
                    .is_err()
                {
                    break;
                }
            }
        }));
    }
    /// Reap before testing the state transition to avoid starting two engines.
    fn reap(&mut self) -> Option<Ending> {
        let outcome = self.child.as_mut()?.try_wait().ok()??;
        self.child = None;
        Some(Ending::of(outcome))
    }
    /// Validate settings again after edits, then launch the adjacent server.
    fn launch(&mut self, cx: &mut Context<Desktop>) -> Result<(), String> {
        self.reap();
        if self.child.is_some() {
            return Err("Waiting for the previous server to stop".into());
        }
        let program = server_run::find_server_program().ok_or("No adjacent server executable")?;
        let settings = connection::read_server_settings(&self.path)?;
        self.checks = preflight::list_checks(Some(&program), Some(&self.path));
        if let Some(check) = self.checks.iter().find(|c| !c.passed) {
            return Err(check.detail.clone());
        }
        let child = server_run::start_server(&program, &self.path, &self.log)?;
        self.child = Some(child);
        self.show_log = false;
        self.run = ServerRun::Starting {
            since: Instant::now(),
        };
        self.follow(settings, cx);
        Ok(())
    }
    /// Stop the connected server, or interrupt our own child before its HTTP listener is ready.
    fn stop(&mut self, restart: bool, cx: &mut Context<Desktop>) {
        if matches!(self.run, ServerRun::Stopping { .. }) {
            return;
        }
        if matches!(self.run, ServerRun::Starting { .. }) {
            if let Some(child) = self.child.take() {
                self.subscription = None;
                self.run = ServerRun::Stopping {
                    then_start: restart,
                };
                let job = cx.background_spawn(async move {
                    server_run::stop_starting_child(child);
                });
                self.stopping = Some(cx.spawn(async move |weak, cx| {
                    job.await;
                    let _ = weak.update(cx, |ui, cx| ui.stopped(restart, cx));
                }));
            }
            return;
        }
        let Some(settings) = self.settings.clone() else {
            return;
        };
        let pid = self.child.as_ref().map(Child::id);
        self.run = ServerRun::Stopping {
            then_start: restart,
        };
        let task = cx.background_spawn(async move { feed::ask_to_stop(&settings) });
        self.stopping = Some(cx.spawn(async move |weak, cx| {
            if let Err(err) = task.await {
                let _ = weak.update(cx, |ui, cx| {
                    let Some(live) = ui.live.as_mut() else { return };
                    if !matches!(live.run, ServerRun::Stopping { .. }) {
                        return;
                    }
                    live.reap();
                    if let Some(child) = live.child.as_ref().filter(|c| Some(c.id()) == pid) {
                        server_run::signal_terminate(child.id());
                    } else if pid.is_none() {
                        live.run = ServerRun::Serving;
                        ui.message = Some(format!("Could not stop the server. {err}"));
                    }
                    cx.notify();
                });
            }
        }));
    }
    /// Give the application quit hook ownership of pending shutdown work.
    fn shutdown(&mut self, cx: &mut Context<Desktop>) -> Option<gpui::Task<()>> {
        if matches!(self.run, ServerRun::Stopping { .. }) {
            return self.stopping.take();
        }
        if matches!(self.run, ServerRun::Starting { .. }) {
            let child = self.child.take()?;
            return Some(
                cx.background_spawn(async move { server_run::stop_starting_child(child) }),
            );
        }
        if self.run != ServerRun::Serving && self.child.is_none() {
            return None;
        }
        let settings = self.settings.clone();
        let mut child = self.child.take();
        Some(cx.background_spawn(async move {
            if !settings.is_some_and(|s| feed::ask_to_stop(&s).is_ok())
                && let Some(c) = child.as_mut()
                && matches!(c.try_wait(), Ok(None))
            {
                server_run::signal_terminate(c.id());
            }
        }))
    }
}
/// Button bounds within the startup card.
fn startup_action(i: usize, y: f32) -> Rect {
    let m = ui();
    [
        m.margin + i as f32 * (m.wide_action() + m.gap),
        y,
        m.wide_action(),
        m.control,
    ]
}
/// Lower edge of the startup card when the log is closed.
fn startup_bottom(y: f32) -> f32 {
    y + ui().control + ui().margin
}
/// The first action follows the card on both adjoining sides.
#[test]
fn startup_margin_is_equal_on_both_axes() {
    let [x, y, _, h] = startup_action(0, 120.);
    assert_eq!(x, startup_bottom(y) - y - h);
}

impl Desktop {
    /// Bind an interactive production window to its own endpoint.
    pub(super) fn connect(
        &mut self,
        mut live: Live,
        w: &mut Window,
        cx: &mut Context<Self>,
        test: bool,
    ) {
        self.running = false;
        self.active.clear();
        match connection::read_server_settings(&live.path) {
            Ok(settings) => live.follow(settings, cx),
            Err(reason) => {
                live.problem = Some(reason);
                live.run = ServerRun::Stopped
            }
        }
        if !test || std::env::args().any(|v| v == "--test-start") {
            live.hooks.push(cx.on_app_quit(move |ui, cx| {
                let stop = ui
                    .live
                    .as_mut()
                    .filter(|l| !test || l.child.is_some())
                    .and_then(|l| l.shutdown(cx));
                async move {
                    if let Some(stop) = stop {
                        stop.await
                    }
                }
            }));
        }
        live.refresh_checks();
        self.live = Some(live);
        self.load_forms();
        if !test {
            self.install_menu(w, cx);
        }
    }
    /// Apply one status, log or failure in feed order.
    pub(super) fn receive(&mut self, event: Reading, cx: &mut Context<Self>) {
        if matches!(event, Reading::Unreachable(_)) && self.running {
            self.disconnected();
        }
        let selected = self.selected_disk().or(self.saved.resume);
        let Some(l) = self.live.as_mut() else { return };
        match event {
            Reading::Status { at, status } => {
                l.reap();
                l.run = l.run.answer();
                l.problem = None;
                self.running = true;
                let changed = l.monitor.update(at, *status);
                if changed {
                    self.map_active();
                    self.reset_activity();
                }
                if self.page == SAVED || self.saved.resume.is_some() {
                    let restore = self.live.as_ref().and_then(|l| {
                        l.monitor
                            .status
                            .models
                            .iter()
                            .enumerate()
                            .find_map(|(i, m)| {
                                if !self.same_store(&m.status) {
                                    return None;
                                }
                                let id = selected?;
                                m.status
                                    .sessions
                                    .iter()
                                    .position(|s| s.saved_id == Some(id))
                                    .map(|j| (i, j))
                            })
                    });
                    self.go(MODELS);
                    self.saved.resume = None;
                    if let Some((i, j)) = restore {
                        self.model = i;
                        self.session = j;
                        self.canvas.reader_open = true;
                    }
                }
                self.sync_reader(cx);
            }
            Reading::Log {
                lines,
                kept,
                restarted,
            } => l.monitor.append(lines, kept, restarted),
            Reading::Unreachable(error) => {
                let ended = l.reap();
                self.running = false;
                if error.refused {
                    if matches!(l.run, ServerRun::Stopping { .. }) && l.child.is_some() {
                        return;
                    }
                    let restart = matches!(l.run, ServerRun::Stopping { then_start: true });
                    l.run = l.run.refuse(ended, Instant::now());
                    if let ServerRun::Failed { ending, .. } = l.run {
                        l.problem = Some(format!("Server ended {}", ending.describe()));
                    }
                    if restart {
                        self.stopped(true, cx)
                    }
                } else {
                    l.problem = Some(error.reason)
                }
            }
        }
        self.resume_saved(cx);
    }
    /// Complete the stop before reading the next endpoint.
    fn stopped(&mut self, restart: bool, cx: &mut Context<Self>) {
        self.disconnected();
        if let Some(l) = &mut self.live {
            l.run = ServerRun::Stopped;
            self.running = false;
            if restart {
                self.start_local(cx)
            } else if l.subscription.is_none()
                && let Some(settings) = l.settings.clone()
            {
                l.follow(settings, cx)
            }
        }
        self.resume_saved(cx);
        cx.notify()
    }
    /// Report launch errors in the same window that requested the action.
    fn start_local(&mut self, cx: &mut Context<Self>) {
        if self.saved.busy {
            self.message = Some("Wait for the saved-state operation to finish.".into());
            return;
        }
        if self.page == SAVED {
            self.saved.resume = self.selected_disk();
        }
        if let Some(l) = &mut self.live
            && let Err(err) = l.launch(cx)
        {
            self.message = Some(err.clone());
            l.problem = Some(err);
            l.run = ServerRun::Failed {
                after: Default::default(),
                ending: Ending::NotStarted,
            };
        }
    }
    /// Confirm a stop before changing the server, including from the menu.
    pub(super) fn power(&mut self, cx: &mut Context<Self>) {
        if let Some(l) = &mut self.live {
            match l.run {
                ServerRun::Serving | ServerRun::Starting { .. } if !self.stop_armed => {
                    self.stop_armed = true
                }
                ServerRun::Serving | ServerRun::Starting { .. } => {
                    self.stop_armed = false;
                    l.stop(false, cx)
                }
                ServerRun::Stopping { .. } => {}
                ServerRun::Unknown if l.problem.is_none() => {}
                ServerRun::Unknown => match connection::read_server_settings(&l.path) {
                    Ok(settings) => l.follow(settings, cx),
                    Err(reason) => self.message = Some(reason),
                },
                _ => self.start_local(cx),
            }
        } else if !self.running {
            let selection = (self.model, self.session, self.canvas.reader_open);
            self.restart(cx);
            if self.running && self.page == SAVED {
                self.go(MODELS);
                if selection.0 < self.active.len() {
                    (self.model, self.session, self.canvas.reader_open) = selection;
                }
            }
        } else if !self.stop_armed {
            self.stop_armed = true
        } else {
            self.disconnected();
            self.message = Some("Simulation stopped".into())
        }
    }
    /// Use the previous address for shutdown and new settings only for startup.
    pub(super) fn restart_local(&mut self, cx: &mut Context<Self>) {
        if !self.save_forms(cx) {
            return;
        }
        self.stop_armed = false;
        if let Some(l) = &mut self.live {
            match l.run {
                ServerRun::Serving | ServerRun::Starting { .. } => l.stop(true, cx),
                ServerRun::Stopping { .. } => self.message = Some("Waiting for shutdown".into()),
                _ => self.start_local(cx),
            }
        }
    }
    /// Connection state and checks keep Settings and Library available offline.
    pub(super) fn offline(&self, f: Frame, win: &Window, cx: &Context<Self>) -> (Div, f32) {
        let l = self.live.as_ref();
        let m = ui();
        let full = f.w;
        let width = full - 2. * m.margin;
        let mut y = m.margin;
        let mut body = widgets::group().child(strong(
            [m.margin, y, width, m.row],
            l.map_or("Stopped", Live::label),
            m.title,
            self.colors.ink,
        ));
        y += m.row;
        if let Some(error) = l.and_then(|l| l.problem.as_ref()) {
            body = body.child(text(
                [m.margin, y, width, m.row],
                error.clone(),
                m.body,
                self.colors.error,
            ));
            y += m.row;
        }
        let title = width * CHECK_TITLE;
        for c in l.into_iter().flat_map(|l| &l.checks) {
            let x = m.margin + title;
            let available = width - title;
            let lines = if c.is_literal() {
                self.typography.literal_lines(win, &c.detail, available)
            } else {
                vec![c.detail.clone()]
            };
            body = body.child(self.colors.rule(m.margin, y, width)).child(text(
                [m.margin, y, title - m.gap, m.row],
                c.title.clone(),
                m.body,
                self.colors.ink,
            ));
            let start = y;
            for (i, line) in lines.into_iter().enumerate() {
                let r = [x, start + i as f32 * m.content, available, m.row];
                body = body.child(if c.is_literal() {
                    self.typography.literal(r, line, self.colors.sub)
                } else {
                    text(
                        r,
                        line,
                        m.body,
                        if c.passed {
                            self.colors.sub
                        } else {
                            self.colors.wait
                        },
                    )
                });
                if i > 0 {
                    y += m.content;
                }
            }
            y += m.row;
        }
        y += m.small;
        for (i, name) in [
            "Settings",
            "Library",
            if l.is_some_and(|l| l.show_log) {
                "Hide log"
            } else {
                "Startup log"
            },
        ]
        .iter()
        .enumerate()
        {
            body = body.child(self.button(
                startup_action(i, y),
                ("offline", i),
                name,
                false,
                move |s, _| match i {
                    0 => s.go(SETTINGS),
                    1 => s.go(LIBRARY),
                    _ => {
                        if let Some(l) = &mut s.live {
                            l.show_log = !l.show_log
                        }
                    }
                },
                cx,
            ));
        }
        if self.saved_available() {
            body = body.child(self.button(
                startup_action(3, y),
                ("offline", 3),
                "Saved states",
                false,
                |s, cx| {
                    s.go(SAVED);
                    s.refresh_saved(cx)
                },
                cx,
            ));
        }
        y = startup_bottom(y);
        if let Some(l) = l.filter(|l| l.show_log) {
            for line in server_run::read_last_lines(&l.log, 200).into_iter().rev() {
                body = body.child(self.typography.literal(
                    [m.margin, y, width, m.line],
                    line,
                    self.colors.sub,
                ));
                y += m.line;
            }
        }
        (
            self.card([0., 0., full, y])
                .children(replay::watch("startup-card"))
                .child(body),
            y,
        )
    }
}
