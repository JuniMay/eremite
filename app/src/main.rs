//! A disconnected model server page. Only the Library inspects local files.
mod chrome;
mod controls;
mod dashboard;
/// Local expert playback.
mod experts;
mod layout;
mod library;
/// Unified memory and the simulated allocation breakdown.
mod memory;
mod model_tabs;
mod pages;
mod paths;
/// Session wrapping and local scrolling.
mod reader;
mod replay;
mod settings;
/// Simulated state branches and session selection.
mod states;
mod visual;
use eremite_gpui::{
    Axis, Design, Finish, Paint, Rect, Style, Theme, Transitions, field::TextField, motion::Cues,
    navigation::Wheel, place, surface::blend, widgets,
};
use gpui::{
    App, Bounds, Context, Div, Entity, FocusHandle, Focusable, FontWeight, KeyBinding,
    KeyDownEvent, MouseButton, MouseDownEvent, QuitMode, Render, ScrollEvent, SharedString,
    TitlebarOptions, Window, WindowBounds, WindowControlArea, WindowOptions, actions, div, point,
    prelude::*, px, rgb, rgba, size,
};
use layout::*;
use library::{Library, Presence};
use serde::Deserialize;
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::OnceLock,
    time::Instant,
};
use visual::*;
actions!(server_window, [Exit, Next, Previous]);

/// Stable gallery measurements and simulated server readings.
#[derive(Deserialize)]
struct Samples {
    /// Opening size.
    window: [f32; 2],
    /// Size of the narrow preview and replay.
    compact: [f32; 2],
    /// Smallest supported viewport.
    minimum: [f32; 2],
    /// Expanded rail.
    sidebar: f32,
    /// Spacing unit for the grid.
    space: f32,
    /// Width of a detail pane.
    detail: f32,
    /// Offline time series.
    series: Vec<Vec<f32>>,
    /// Request fixtures.
    requests: Vec<[String; 4]>,
    /// Log fixtures.
    log: Vec<[String; 3]>,
    /// Accessible labels shared by overview items and detail panes.
    tiles: [String; LOG + 1],
    /// Simulated route sampling parameters.
    experts: experts::Simulation,
    /// Illustrative memory budget in GiB, separate from the host machine.
    allocation: memory::Allocation,
    /// Number of extra model names for the optional overflow demonstration.
    sample_tabs: usize,
    /// Example running models.
    models: Vec<String>,
}
/// Sample data never comes from a server.
fn data() -> &'static Samples {
    /// Decode examples once across render passes.
    static DATA: OnceLock<Samples> = OnceLock::new();
    DATA.get_or_init(|| {
        serde_json::from_str(include_str!("../assets/samples.json")).expect("server samples")
    })
}
/// Shared server appearance for controls and page measurements.
fn design() -> Design {
    /// Parsed once for this example.
    static STYLE: OnceLock<Design> = OnceLock::new();
    *STYLE.get_or_init(|| {
        let mut d = Design::default()
            .with_style(
                Style::from_json(include_str!("../assets/style.json")).expect("preview measures"),
            )
            .with_theme(
                Theme::from_json(include_str!("../assets/theme.json")).expect("preview colors"),
            );
        d.bounce = false;
        d.with_corner_reference(Some(control_height(d)))
            .expect("control reference")
    })
}
/// First five tabs sit inside the server page. The remaining tabs belong to Settings.
const PAGES: [&str; 9] = [
    "Overview", "Memory", "History", "Models", "Library", "Server", "Models", "Tools", "Clients",
];
/// First settings page.
const SETTINGS: usize = 5;
/// Stable feedback identifier.
type Id = (&'static str, usize);
/// State owned by one desktop window.
struct Desktop {
    /// Shared style and theme.
    d: Design,
    /// Chart and label colors for the same appearance.
    colors: Colors,
    /// Per-window control rendering.
    paint: Paint,
    /// Hover and press animations.
    cues: Cues,
    /// Library-owned state for named panels, indicators and rows.
    motion: Transitions,
    /// Last scroll position while a previous page leaves the viewport.
    offsets: [f32; PAGES.len()],
    /// Root focus for keyboard navigation.
    focus: FocusHandle,
    /// Explicit rail preference, or automatic sizing on the first launch.
    collapsed: Option<bool>,
    /// Main navigation target.
    page: usize,
    /// Last server tab before entering settings.
    previous: usize,
    /// Last section rendered on the outgoing settings rail.
    last_settings: usize,
    /// Current tile detail.
    detail: Option<usize>,
    /// Keep the last panel available during its exit.
    drawer: Option<usize>,
    /// Smooth movement of the current page.
    scroll: Wheel,
    /// Elapsed time reference.
    last: Instant,
    /// Optional fade deadline.
    wake: Option<Instant>,
    /// Simulated server status.
    running: bool,
    /// Whether stop needs confirmation.
    stop_armed: bool,
    /// Sample aggregation interval.
    period: usize,
    /// History series in focus.
    history: usize,
    /// Expanded server log.
    logs: bool,
    /// Log query editor.
    query: Entity<TextField>,
    /// Model query editor.
    search: Entity<TextField>,
    /// User-initiated path and inventory choices.
    chooser: paths::Chooser,
    /// Discovered checkpoints and recipes.
    library: Library,
    /// One model strip with overflow search.
    tabs: model_tabs::ModelTabs,
    /// Selected inventory entry.
    selected: Option<usize>,
    /// Inventory category.
    filter: usize,
    /// Simulated transfer progress by part or model.
    transfers: HashMap<String, pages::Transfer>,
    /// Ordered inventory indices active in this simulated run.
    active: Vec<usize>,
    /// Current simulated runtime model.
    model: usize,
    /// States or experts.
    experts: bool,
    /// Replay position, independent of the selected model.
    routes: experts::Playback,
    /// Local viewport of the expanded key/value cache tree.
    canvas: states::Canvas,
    /// Selected session.
    session: usize,
    /// Simulated unloaded sessions.
    unloaded: HashSet<(String, usize)>,
    /// Simulated deleted sessions.
    deleted: HashSet<(String, usize)>,
    /// Confirmation for a simulated destructive action.
    confirm: bool,
    /// Raw session text.
    raw: bool,
    /// Per-format scroll positions and wrapped messages.
    reader: reader::Reader,
    /// Replays store the most recent copy locally and never touch the system clipboard.
    replay_copy: Option<String>,
    /// Show a short acknowledgement on the button itself.
    copied_until: Option<Instant>,
    /// Current model settings page.
    configured: Option<usize>,
    /// Local, per-model form state.
    forms: settings::Forms,
    /// Short-lived in-window feedback.
    message: Option<String>,
}
impl Desktop {
    /// Start on the overview, with all changes confined to the example.
    fn new(library: Library, replay: bool, win: &mut Window, cx: &mut Context<Self>) -> Self {
        let d = design();
        let focus = cx.focus_handle();
        win.focus(&focus, cx);
        // Transient controls may disappear on use. Keep Escape and keyboard traversal available.
        cx.on_focus_lost(win, |s, w, cx| w.focus(&s.focus, cx))
            .detach();
        let mut search = |hint: &str| {
            let f = cx.new(|cx| TextField::new("", hint, cx));
            cx.observe(&f, |s, _, cx| {
                s.scroll = Wheel::default();
                cx.notify()
            })
            .detach();
            f
        };
        let query = search("Search log");
        let search = search("Find a model");
        let active = data()
            .models
            .iter()
            .filter_map(|name| {
                library
                    .installed()
                    .find(|(_, m)| &m.name == name)
                    .map(|(i, _)| i)
            })
            .collect::<Vec<_>>();
        let configured = active.first().copied().or_else(|| library.selection(None));
        cx.observe_window_activation(win, |s, w, cx| {
            if !w.is_window_active() {
                s.release_pointer();
                s.cues.clear();
                cx.notify()
            }
        })
        .detach();
        Self {
            d,
            colors: Colors::new(d),
            paint: Paint::default(),
            cues: Cues::default(),
            motion: Transitions::default(),
            offsets: [0.; PAGES.len()],
            focus,
            collapsed: None,
            page: 0,
            previous: 0,
            last_settings: SETTINGS,
            detail: None,
            drawer: None,
            scroll: Wheel::default(),
            last: Instant::now(),
            wake: None,
            running: true,
            stop_armed: false,
            period: 0,
            history: 0,
            logs: false,
            query,
            search,
            active,
            library,
            chooser: Default::default(),
            tabs: model_tabs::ModelTabs::new(cx),
            selected: None,
            filter: 0,
            transfers: HashMap::new(),
            model: 0,
            experts: false,
            routes: Default::default(),
            session: 0,
            canvas: Default::default(),
            unloaded: HashSet::new(),
            deleted: HashSet::new(),
            confirm: false,
            raw: false,
            reader: reader::Reader::new(win),
            replay_copy: replay.then(String::new),
            copied_until: None,
            configured,
            forms: Default::default(),
            message: None,
        }
    }
    /// End capture on mouse up, focus loss or navigation.
    fn release_pointer(&mut self) {
        self.reader.release();
        self.tabs.results.drag = None;
        self.tabs.scroll.drag = None;
        self.canvas.drag = None;
    }
    /// Respond only to an explicit copy command in the visible session.
    fn copy_session(&mut self, whole: bool, cx: &mut Context<Self>) {
        let Some(value) = self.reader.copy(self.raw, whole) else {
            return;
        };
        if let Some(test) = &mut self.replay_copy {
            value.clone_into(test)
        } else {
            cx.write_to_clipboard(gpui::ClipboardItem::new_string(value.to_owned()));
        }
        self.copied_until = Some(Instant::now() + std::time::Duration::from_secs(1));
        cx.notify()
    }
    /// Switch pages without touching the host's running processes.
    fn go(&mut self, page: usize) {
        if self.page < SETTINGS {
            self.previous = self.page
        }
        self.tabs.open = false;
        if page >= SETTINGS {
            self.last_settings = page;
        }
        if self.page != page {
            self.release_pointer();
            // A hidden wheel no longer advances its fade deadline.
            self.tabs.scroll.cancel();
            self.tabs.results.cancel();
            self.canvas = Default::default();
            self.copied_until = None;
            self.offsets[self.page] = self.scroll.position();
            self.scroll = Wheel::default();
            self.page = page;
        }
        self.detail = None;
        self.stop_armed = false;
        self.confirm = false;
        self.message = None;
    }
    /// Close the most local surface first.
    fn escape(&mut self) {
        if self.canvas.reader_open && !self.confirm {
            self.close_reader();
            return;
        }
        if self.detail.take().is_some() {
            return;
        }
        if self.stop_armed || self.confirm {
            self.stop_armed = false;
            self.confirm = false;
            return;
        }
        if self.message.take().is_some() {
            return;
        }
        if self.page >= SETTINGS {
            self.go(self.previous)
        } else if self.page != 0 {
            self.go(0)
        }
    }
}
impl Render for Desktop {
    /// Schedule frames during motion and simulated transfers, and sleep while idle.
    fn render(&mut self, w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32();
        self.last = now;
        self.copied_until = self.copied_until.filter(|t| *t > now);
        let size = w.viewport_size();
        let mut running = self.cues.advance(self.d, now);
        running |= self.canvas.advance(self.d, dt);
        self.motion.begin(self.d, now);
        self.d.dark_mix = self.motion.disclosure("appearance", self.d.dark()).fraction;
        self.colors = Colors::new(self.d);
        let detail = self
            .motion
            .disclosure("drawer", self.detail.is_some() && self.page == 0);
        let folded = self
            .collapsed
            .unwrap_or_else(|| Frame::narrow(size.width.as_f32()));
        let narrow = self.motion.disclosure("rail-width", folded);
        let f = Frame::animated(
            size.width.as_f32().max(data().minimum[0]),
            size.height.as_f32().max(data().minimum[1]),
            if self.page == 0 {
                detail
            } else {
                eremite_gpui::Disclosure { fraction: 0. }
            },
            narrow.fraction,
        );
        if self.detail.is_some() || detail.fraction == 0. {
            self.drawer = self.detail;
        }
        for progress in self.transfers.values_mut() {
            running |= progress.advance(dt);
        }
        let playing =
            self.page == 3 && self.running && self.experts && w.is_visible() && !self.d.reduced;
        self.routes.advance(now, playing);
        if self.page == 3 {
            running |= self
                .tabs
                .advance(f, self.tab_count(), self.model, self.d, dt, now);
        } else if self.page == 7 {
            running |= self.tabs.advance_results(f, self.d, dt, now);
        }
        let room = ui().model_room(f.h);
        let active = self.model_source(self.model);
        let chat = active.is_some_and(|i| self.library.entries[i].kind == "Chat");
        let rect = states::text_rect(f.w, room - if chat { ui().band } else { 0. });
        if let Some(model) = active
            && chat
            && self.running
            && self.page == 3
            && self.canvas.reader_open
            && !self.experts
        {
            self.reader.prepare(model, self.session, rect);
        }
        running |= self.reader.advance(now, dt, self.d);
        self.paint.begin(self.d);
        let mut root = div()
            .id("server-window")
            .relative()
            .size_full()
            .overflow_hidden()
            .bg(rgb(self.d.paper()))
            .track_focus(&self.focus)
            .text_size(px(ui().body))
            .line_height(px(self.d.content()))
            .text_color(rgb(self.colors.ink))
            .on_action(|_: &Exit, w, _| w.remove_window())
            .on_action(|_: &Next, w, cx| w.focus_next(cx))
            .on_action(|_: &Previous, w, cx| w.focus_prev(cx))
            .capture_key_down(cx.listener(move |s, e: &KeyDownEvent, w, cx| {
                let k = &e.keystroke;
                if s.tabs.open {
                    if s.picker_key(k.key.as_str()) {
                        if !s.tabs.open {
                            w.focus(&s.focus, cx)
                        }
                        cx.stop_propagation();
                        cx.notify();
                    }
                    return;
                }
                if chat && s.page == 3 && s.running && !s.experts && s.canvas.key(k.key.as_str()) {
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                if k.key == "escape" {
                    s.escape();
                    w.focus(&s.focus, cx);
                    cx.stop_propagation();
                    cx.notify()
                }
                if k.modifiers.platform || k.modifiers.control {
                    if chat
                        && s.canvas.reader_open
                        && s.running
                        && s.page == 3
                        && !s.experts
                        && !k.modifiers.alt
                        && !k.modifiers.shift
                    {
                        match k.key.as_str() {
                            "a" => s.reader.select_all(s.raw),
                            "c" => s.copy_session(false, cx),
                            _ => {}
                        }
                        if matches!(k.key.as_str(), "a" | "c") {
                            cx.stop_propagation();
                            cx.notify();
                            return;
                        }
                    }
                    match k.key.as_str() {
                        "," => s.go(SETTINGS),
                        "1" | "2" | "3" | "4" | "5" => s.go(k.key.parse::<usize>().unwrap() - 1),
                        _ => return,
                    }
                    cx.stop_propagation();
                    cx.notify()
                }
            }))
            .on_mouse_move(cx.listener(move |s, e: &gpui::MouseMoveEvent, _, cx| {
                if s.tabs.pan(e.position.x.as_f32()) {
                    cx.notify();
                    return;
                }
                if s.tabs.results.drag.is_some() {
                    s.tabs.drag(e.position.y.as_f32(), s.d);
                    cx.notify();
                    return;
                }
                if s.canvas.move_to(e.position) || s.reader.drag(e.position, rect[3]) {
                    cx.notify()
                }
            }))
            .capture_any_mouse_up(cx.listener(|s, _, _, cx| {
                if s.tabs.scroll.drag.is_some() {
                    cx.notify()
                }
                s.release_pointer()
            }))
            .on_mouse_up_out(
                gpui::MouseButton::Left,
                cx.listener(|s, _, _, _| s.release_pointer()),
            )
            .child(self.rail(f, cx))
            .child(self.header(f, cx));
        let panels = self.motion.panels("navigation", Axis::Vertical, self.page);
        let mut height = 0.;
        let pages = panels.paint([0., 0., f.w, f.h], |key| {
            let (content, full) = match key {
                0 => self.overview(f, cx),
                1 => replay::measure(f, || self.memory(f.w, f.h, w, cx)),
                2 => self.history_page(f.w, w, cx),
                3 => self.models(f.w, f.h, cx),
                4 => replay::time_library(|| self.catalog(f.w, w, cx)),
                _ => self.settings(key, f.w, w, cx),
            };
            let offset = if key == self.page {
                height = full;
                running |= self
                    .scroll
                    .advance((0., (full - f.h).max(0.)), dt, self.d, now);
                self.scroll.position()
            } else {
                self.offsets[key]
            };
            place(0., -offset, f.w, full.max(f.h)).child(content)
        });
        if let Some(at) = self
            .scroll
            .wake_up()
            .into_iter()
            .chain(self.routes.next)
            .chain(self.tabs.scroll.wake_up())
            .chain(self.tabs.results.wake_up())
            .chain(self.reader.wake())
            .chain(self.copied_until)
            .min()
            .filter(|at| Some(*at) != self.wake)
        {
            self.wake = Some(at);
            let wait = cx
                .background_executor()
                .timer(at.saturating_duration_since(now));
            cx.spawn(async move |entity, cx| {
                wait.await;
                let _ = entity.update(cx, |s, cx| {
                    if s.wake == Some(at) {
                        s.wake = None;
                        cx.notify()
                    }
                });
            })
            .detach()
        }
        root = root.child(
            place(f.x, f.y, f.w, f.h)
                .children(replay::watch("frame-end"))
                .id("page")
                .overflow_hidden()
                .child(pages)
                .on_scroll(cx.listener(|s, e: &ScrollEvent, _, cx| {
                    let dy = e.delta.pixel_delta(px(s.d.row())).y.as_f32();
                    s.scroll
                        .bump(-dy, matches!(e.delta, gpui::ScrollDelta::Pixels(_)), s.d);
                    cx.notify()
                })),
        );
        if self.scroll.max > 0. {
            let h = f.h * f.h / height;
            let width = ui().unit;
            let end = f.x + f.w;
            let right = if f.split && self.drawer.is_some() {
                f.drawer[0]
            } else {
                f.width
            };
            root = root.child(
                place(
                    end + (right - end - width) / 2.,
                    f.y + (f.h - h) * self.scroll.position() / self.scroll.max,
                    width,
                    h,
                )
                .rounded_full()
                .bg(rgb(self.colors.faint))
                .opacity(0.27 + 0.48 * self.scroll.thumb.value.clamp(0., 1.)),
            );
        }
        if let Some(id) = self.drawer.filter(|_| self.page == 0) {
            root = root.child(self.inspector(f, id, detail.fraction, cx))
        }
        if let Some(message) = &self.message {
            let m = ui();
            let width =
                (text_width(w, message, m.body, FontWeight::NORMAL) + 2. * m.inset).min(f.w);
            let notice = self
                .paint
                .wash(
                    [
                        f.x + (f.w - width) / 2.,
                        f.height - m.group_header - m.inset,
                        width,
                        m.group_header,
                    ],
                    self.d.radius(m.group_header),
                    self.colors.ink,
                    1.,
                )
                .child(
                    text(
                        [m.small, 0., width - 2. * m.small, m.group_header],
                        message.clone(),
                        m.body,
                        self.colors.surface,
                    )
                    .justify_center(),
                );
            root = root.child(self.hit(notice, ("notice", 0), "Dismiss message", |_, _| {}, cx));
        }
        if matches!(self.page, 3 | 7) {
            root = root.child(self.model_picker(f, w, cx));
        }
        root = root.child(self.footer_tip(f, w));
        self.paint.end(w);
        self.motion.end(w);
        if running && w.is_visible() {
            w.request_animation_frame()
        }
        root
    }
}
/// Keep the system frame in the same appearance as the page.
fn sync_appearance(cx: &App, dark: bool) {
    cx.set_window_appearance(Some(if dark {
        gpui::WindowAppearance::Dark
    } else {
        gpui::WindowAppearance::Light
    }));
}
/// Use the whole content area, retaining the native controls and a system window name.
fn window_chrome() -> TitlebarOptions {
    // Center the standard 14-point macOS window buttons in the shared header.
    const LIGHT_DIAMETER: f32 = 14.;
    TitlebarOptions {
        title: Some("Eremite — Model server".into()),
        appears_transparent: true,
        traffic_light_position: Some(point(
            px(ui().margin),
            px((ui().nav_top - LIGHT_DIAMETER) / 2.),
        )),
    }
}
/// Launch without linking a client, native shim, inference runtime or service.
fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    let scan = args.iter().any(|s| s == "--inventory");
    let motion_check = args.iter().any(|s| s == "--motion-check");
    let review = args.iter().any(|s| s == "--review-check");
    let empty = args.iter().any(|s| s == "--empty-check");
    let resizing = args.iter().any(|s| s == "--resize-check");
    let polish = args.iter().any(|s| s == "--visual-check");
    let cache = args.iter().any(|s| s == "--kv-check");
    let scale = args.iter().any(|s| s == "--scale-check");
    let choices = args.iter().any(|s| s == "--choice-check");
    let edges = args.iter().any(|s| s == "--edges-check");
    let audit = args.iter().any(|s| s == "--layout-check");
    let rail_check = args.iter().any(|s| s == "--sidebar-check");
    let timing = args.iter().any(|s| s == "--library-check");
    let many = args.iter().any(|s| s == "--many-models");
    let smoke = edges
        || choices
        || audit
        || rail_check
        || timing
        || scale
        || cache
        || resizing
        || polish
        || empty
        || review
        || motion_check
        || args.iter().any(|s| s == "--smoke");
    let path = args
        .windows(2)
        .find(|s| s[0] == "--models")
        .map(|s| PathBuf::from(&s[1]))
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("pass --models DIR")).join("Models")
        });
    let library = if empty {
        Library {
            root: path,
            entries: Vec::new(),
            error: None,
        }
    } else {
        Library::open(path)
    };
    if scan {
        for m in &library.entries {
            println!(
                "{}  {}  {}  {}  {}  {}",
                m.name,
                m.kind,
                m.state.label(),
                m.supported,
                m.downloadable(),
                m.ready()
            )
        }
        return;
    }
    let small = args.iter().any(|s| s == "--compact");
    let [width, height] = if small { data().compact } else { data().window };
    gpui_platform::application()
        .with_quit_mode(QuitMode::LastWindowClosed)
        .run(move |cx| {
            sync_appearance(cx, design().dark());
            cx.bind_keys([
                KeyBinding::new("cmd-q", Exit, None),
                KeyBinding::new("cmd-w", Exit, None),
                KeyBinding::new("ctrl-q", Exit, None),
                KeyBinding::new("tab", Next, None),
                KeyBinding::new("shift-tab", Previous, None),
            ]);
            let bounds = Bounds::centered(None, size(px(width), px(height)), cx);
            let opening = cx.open_window(
                WindowOptions {
                    titlebar: Some(window_chrome()),
                    window_background: gpui::WindowBackgroundAppearance::Transparent,
                    app_owns_titlebar_drag: true,
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    window_min_size: Some(size(px(data().minimum[0]), px(data().minimum[1]))),
                    focus: !smoke || timing,
                    ..Default::default()
                },
                move |w, cx| {
                    let view = cx.new(|cx| {
                        let mut preview = Desktop::new(library, smoke, w, cx);
                        if many && !smoke {
                            preview.tabs.samples = true;
                            preview.go(3);
                        }
                        preview
                    });
                    if timing {
                        cx.activate(true)
                    }
                    if smoke {
                        let v = view.clone();
                        w.on_next_frame(move |w, cx| {
                            if timing {
                                w.activate_window()
                            }
                            if edges {
                                replay::edges(v, 0, Instant::now(), w, cx)
                            } else if choices {
                                replay::choices(v, 0, Instant::now(), w, cx)
                            } else if audit {
                                replay::layout_check(v, 0, Instant::now(), w, cx)
                            } else if rail_check {
                                replay::sidebar(v, 0, Instant::now(), w, cx)
                            } else if scale || timing {
                                replay::scale(v, 0, Instant::now(), timing, w, cx)
                            } else if cache {
                                replay::cache(v, 0, Instant::now(), w, cx)
                            } else if resizing {
                                replay::resize(v, 0, Instant::now(), w, cx)
                            } else if polish {
                                replay::polish(v, 0, Instant::now(), w, cx)
                            } else if empty {
                                replay::empty(v, 0, Instant::now(), w, cx)
                            } else if review {
                                replay::review(v, 0, Instant::now(), small, w, cx)
                            } else if motion_check {
                                replay::observe(v, 0, Instant::now(), w, cx)
                            } else {
                                replay::run(v, 0, Instant::now(), small, w, cx)
                            }
                        })
                    } else {
                        cx.activate(true)
                    }
                    view
                },
            );
            cx.spawn(async move |cx| {
                if let Err(e) = opening.await {
                    eprintln!("Could not open preview: {e}");
                    cx.update(|cx| cx.quit());
                }
            })
            .detach();
        })
}
