// Eremite desktop. The HTTP client and native shell share one window.
// Keep the regression runner in its own Cargo target.
#[cfg(all(feature = "snapshots", not(test)))]
const _: () = assert!(
    matches!(env!("CARGO_BIN_NAME").as_bytes(), b"window-checks"),
    "Use the window-checks example for replay tests. Build eremite-app without snapshots."
);
/// Visual preferences owned by each window.
mod appearance;
#[cfg(test)]
mod boundary;
mod chrome;
mod controls;
mod dashboard;
/// Saved desktop preferences, independent of server settings.
mod desktop;
/// Local expert playback.
mod experts;
mod layout;
mod library;
mod live;
/// Unified memory and the simulated allocation breakdown.
mod memory;
/// Isolated desktop interactions on the in-memory test platform.
#[cfg(all(test, feature = "snapshots"))]
mod mock;
mod model_tabs;
mod monitor;
mod native;
mod pages;
mod paths;
mod preferences;
/// Session wrapping and local scrolling.
mod reader;
#[cfg(feature = "snapshots")]
mod replay;
/// In a regular build the optimizer removes all instrumentation.
#[cfg(not(feature = "snapshots"))]
mod replay {
    use super::*;
    /// No measurement element in production.
    pub fn watch(_: &'static str) -> Option<Div> {
        None
    }
    /// Render the normal tree without a timing sample.
    pub fn measure<T>(_: Frame, build: impl FnOnce() -> T) -> T {
        build()
    }
    /// Render the normal inventory.
    pub fn time_library(build: impl FnOnce() -> (Div, f32)) -> (Div, f32) {
        build()
    }
}
mod cache_tag;
/// Locked, offline inventory of persisted KV states.
mod saved;
mod settings;
#[cfg(any(test, feature = "snapshots"))]
mod simulation;
/// Shared state branches and session selection.
mod states;
mod transfers;
mod visual;
use eremite_gpui::viewport::{Divider, Pane, ScrollEdge};
use eremite_gpui::{
    Axis, Design, Paint, Rect, Style, Theme, Transitions, field::TextField, motion::Cues,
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
actions!(server_window, [Exit, Hide, OpenSettings, Next, Previous]);

/// Window layout shared by every desktop build.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Layout {
    /// Ordered fonts for the fixed-width session reader.
    fonts: Vec<String>,
    /// Upper bound for zooming the cache tree.
    max_zoom: f32,
    /// Minimum visible branches before scrolling the page.
    session_rows: usize,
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
    /// Default ratio of background visible through the expanded sidebar.
    sidebar_transparency: f32,
    /// Width of a detail pane.
    detail: f32,
    /// Accessible labels shared by overview items and detail panes.
    tiles: [String; LOG + 1],
}
/// Load window geometry once and keep example data out of the shipping binary.
fn data() -> &'static Layout {
    static LAYOUT: OnceLock<Layout> = OnceLock::new();
    LAYOUT.get_or_init(|| {
        serde_json::from_str(include_str!("../assets/layout.json")).expect("window layout")
    })
}
/// Shared server appearance for controls and page measurements.
fn design() -> Design {
    /// Parsed once for this application.
    static STYLE: OnceLock<Design> = OnceLock::new();
    *STYLE.get_or_init(|| {
        let mut d = Design::default()
            .with_style(
                Style::from_json(include_str!("../assets/style.json")).expect("desktop measures"),
            )
            .with_theme(
                Theme::from_json(include_str!("../assets/theme.json")).expect("desktop colors"),
            );
        d.bounce = false;
        d.with_corner_reference(Some(control_height(d)))
            .expect("control reference")
    })
}
/// Stable page identifiers are shared by navigation, shortcuts and window actions.
const PAGES: [&str; 11] = [
    "Overview",
    "Memory",
    "History",
    "Models",
    "Library",
    "Server",
    "Models",
    "Tools",
    "Clients",
    "Saved states",
    "Appearance",
];
/// Activity and session views for running models.
const MODELS: usize = 3;
/// Inventory and the selected checkpoint share one navigation entry.
const LIBRARY: usize = 4;
/// Per-model form within Library.
const MODEL_FORM: usize = 6;
/// First server settings page.
const SETTINGS: usize = 5;
/// Result ranking and external search settings.
const TOOLS: usize = 7;
/// Client setup and launcher settings.
const CLIENTS: usize = 8;
/// Local disk inventory, available only after the server stops.
const SAVED: usize = 9;
/// Local preferences are independent of the server settings.
const APPEARANCE: usize = 10;
/// Settings destinations in display order, shared by layout and navigation.
const SETTINGS_PAGES: [usize; 5] = [SETTINGS, LIBRARY, TOOLS, CLIENTS, APPEARANCE];
/// Return the owning page for nested model settings.
fn destination(page: usize) -> usize {
    if page == MODEL_FORM { LIBRARY } else { page }
}
/// Stable feedback identifier.
type Id = (&'static str, usize);
/// State owned by one desktop window.
struct Desktop {
    /// Absent for isolated replays.
    live: Option<live::Live>,
    /// Only attached to a window with its own preferences file.
    store: Option<desktop::Store>,
    /// Active downloads survive page switches.
    downloads: transfers::Downloads,
    /// Saved state management is independent of the live transcript.
    saved: saved::Saved,
    /// Responses for the selected model and cache entry.
    session_data: states::Selection,
    /// Shared style and theme.
    d: Design,
    /// Chart and label colors for the same appearance.
    colors: Colors,
    /// Window-only display preferences.
    appearance: appearance::Appearance,
    /// Shared type roles and physical glyph measurements.
    typography: Typography,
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
    /// Secondary navigation expands above the footer without replacing the top group.
    settings_open: bool,
    /// Dragged and automatic widths.
    widths: Widths,
    /// Independently scrolling Library columns.
    inventory: Pane,
    /// Detail content for the selected checkpoint.
    model_form: Pane,
    /// Remember offsets by checkpoint and Files or Settings tab while sliding.
    detail_offsets: HashMap<(usize, usize), f32>,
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
    /// Search within either presentation of the selected session.
    find_text: Entity<TextField>,
    /// Model query editor.
    search: Entity<TextField>,
    /// User-initiated path and inventory choices.
    chooser: paths::Chooser,
    /// Discovered checkpoints and recipes.
    library: Library,
    /// One model strip with overflow search.
    tabs: model_tabs::ModelTabs,
    /// Family groups explicitly folded by the user.
    folded_families: HashSet<String>,
    /// Window-local source list displayed in the detail column.
    folders_open: bool,
    /// Selected inventory entry.
    selected: Option<usize>,
    /// Inventory category.
    filter: usize,
    /// Hovered or keyboard-selected choice while the Library filter is open.
    filter_cursor: Option<usize>,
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
    #[cfg(any(test, feature = "snapshots"))]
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
        #[cfg(not(any(test, feature = "snapshots")))]
        assert!(!replay);
        let d = design();
        let typography = Typography::new(win);
        let focus = cx.focus_handle();
        win.focus(&focus, cx);
        // Transient controls may disappear on use. Keep Escape and keyboard traversal available.
        cx.on_focus_lost(win, |s, w, cx| w.focus(&s.focus, cx))
            .detach();
        let mut search = |hint: &str| {
            let f = cx.new(|cx| TextField::new("", hint, cx));
            cx.observe(&f, |s, _, cx| {
                s.scroll = Wheel::default();
                if matches!(s.page, LIBRARY | MODEL_FORM) {
                    s.inventory = Pane::default();
                }
                cx.notify()
            })
            .detach();
            f
        };
        let query = search("Search log");
        let search = search("Search");
        let find_text = cx.new(|cx| TextField::new("", "Find in conversation", cx));
        #[cfg(not(any(test, feature = "snapshots")))]
        let active = Vec::<usize>::new();
        #[cfg(any(test, feature = "snapshots"))]
        let active = simulation::samples()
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
                s.filter_cursor = None;
                s.tabs.open = false;
                s.cues.clear();
                cx.notify()
            }
        })
        .detach();
        Self {
            live: None,
            store: None,
            downloads: Default::default(),
            saved: Default::default(),
            session_data: Default::default(),
            d,
            appearance: appearance::Appearance::new(cx),
            colors: Colors::new(d),
            paint: Paint::default(),
            cues: Cues::default(),
            motion: Transitions::default(),
            offsets: [0.; PAGES.len()],
            focus,
            collapsed: None,
            page: 0,
            previous: 0,
            settings_open: false,
            widths: Widths::default(),
            inventory: Pane::default(),
            model_form: Pane::default(),
            detail_offsets: HashMap::new(),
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
            find_text,
            search,
            active,
            library,
            chooser: Default::default(),
            tabs: model_tabs::ModelTabs::new(cx),
            folded_families: HashSet::new(),
            folders_open: false,
            selected: None,
            filter: 0,
            filter_cursor: None,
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
            reader: reader::Reader::new(&typography),
            typography,
            #[cfg(any(test, feature = "snapshots"))]
            replay_copy: replay.then(String::new),
            copied_until: None,
            configured,
            forms: Default::default(),
            message: None,
        }
    }
    /// End capture on mouse up, focus loss or navigation.
    fn release_pointer(&mut self) {
        if self.appearance.slider.down() {
            self.appearance.slider.cancel();
        }
        self.widths.dragging = None;
        self.scroll.drag = None;
        self.inventory.scroll.drag = None;
        self.model_form.scroll.drag = None;
        self.reader.release();
        self.tabs.results.drag = None;
        self.tabs.scroll.drag = None;
        self.canvas.drag = None;
    }
    /// Respond only to an explicit copy command in the visible session.
    fn copy_session(&mut self, whole: bool, cx: &mut Context<Self>) {
        if !self.text_ready() {
            return;
        }
        let Some(value) = self.reader.copy(self.raw, whole) else {
            return;
        };
        self.copy_text(value.to_owned(), cx);
        self.copied_until = Some(Instant::now() + std::time::Duration::from_secs(1));
        cx.notify()
    }
    /// Test windows keep copies in memory. Other windows use the system clipboard.
    fn copy_text(&mut self, value: String, cx: &mut Context<Self>) {
        #[cfg(any(test, feature = "snapshots"))]
        if let Some(test) = &mut self.replay_copy {
            *test = value;
            return;
        }
        cx.write_to_clipboard(gpui::ClipboardItem::new_string(value));
    }
    /// Activity pages cannot be entered by a shortcut, a menu action or a stale click while stopped.
    fn go(&mut self, page: usize) {
        if page == SAVED && !self.saved_available() {
            return;
        }
        self.filter_cursor = None;
        self.saved.cancel();
        if !self.running && matches!(page, 1..=MODELS) {
            return;
        }
        if self.page < LIBRARY {
            self.previous = self.page;
        }
        self.tabs.open = false;
        if SETTINGS_PAGES.contains(&destination(page)) {
            self.settings_open = true;
        }
        if page == MODEL_FORM {
            self.selected = self.configured;
        }
        if self.page != page && matches!(page, LIBRARY | MODEL_FORM) {
            self.restore_detail(page);
            self.folders_open = false;
        }
        if self.page != page {
            self.release_pointer();
            self.inventory.scroll.cancel();
            self.model_form.scroll.cancel();
            // A hidden wheel no longer advances its fade deadline.
            self.tabs.scroll.cancel();
            self.tabs.results.cancel();
            self.canvas = Default::default();
            self.copied_until = None;
            self.offsets[self.page] = self.scroll.position();
            self.scroll = Wheel::default();
            if self.page == SAVED || page == SAVED {
                self.model = 0;
                self.session = 0;
                self.experts = false;
                self.saved.choosing = false;
                self.invalidate_session();
            }
            self.page = page;
        }
        self.detail = None;
        self.stop_armed = false;
        self.confirm = false;
        self.message = None;
    }
    /// Leave live views immediately on a lost connection. Draft settings and scans remain valid.
    fn disconnected(&mut self) {
        self.saved.resume = self.selected_disk().or(self.saved.resume);
        self.running = false;
        self.stop_armed = false;
        self.detail = None;
        self.drawer = None;
        if matches!(self.page, 1..=MODELS) {
            self.go(0);
        }
        if matches!(self.previous, 1..=MODELS) {
            self.previous = 0;
        }
        self.canvas = Default::default();
        self.invalidate_session();
    }
    /// Resize from captured coordinates, independent of the current interpolated width.
    fn resize(&mut self, x: f32, f: Frame) -> bool {
        match self.widths.dragging {
            Some(Resize::Sidebar(drag)) => {
                self.collapsed = Some(self.widths.resize_rail(drag.at(x)))
            }
            Some(Resize::Reader(drag)) => {
                let usable = f.w - data().space;
                self.widths.tree = Some((drag.at(x) / usable).clamp(0., 1.));
            }
            None => return false,
        }
        true
    }
    /// Close the most local surface first.
    fn escape(&mut self) {
        if self.appearance.slider.down() {
            self.appearance.slider.cancel();
            return;
        }
        if self.page == SAVED && self.saved.cancel_armed() {
            return;
        }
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
        if self.page == SAVED || self.page == MODEL_FORM {
            self.go(if self.page == MODEL_FORM { LIBRARY } else { 0 })
        } else if self.page == LIBRARY && self.folders_open {
            self.folders_open = false;
        } else if self.page >= LIBRARY {
            self.go(self.previous)
        } else if self.page != 0 {
            self.go(0)
        }
    }
}
impl Render for Desktop {
    /// Schedule frames during motion and simulated transfers, and sleep while idle.
    fn render(&mut self, w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        #[cfg(all(test, feature = "snapshots"))]
        let now = self.last + std::time::Duration::from_secs_f32(1. / 60.);
        #[cfg(not(all(test, feature = "snapshots")))]
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32();
        self.last = now;
        self.copied_until = self.copied_until.filter(|t| *t > now);
        let size = w.viewport_size();
        self.typography.measure(w);
        self.reader.set_fonts(&self.typography);
        self.motion.begin_with_appearance(&mut self.d, now);
        let mut running = self.cues.advance(self.d, now);
        self.appearance.slider.design = self.d;
        self.appearance.slider.update(now);
        running |= self.appearance.slider.moving();
        running |= self.canvas.advance(self.d, dt);
        self.colors = Colors::new(self.d);
        let detail = self
            .motion
            .disclosure("drawer", self.detail.is_some() && self.page == 0);
        let auto = Frame::narrow(size.width.as_f32());
        if auto && !self.widths.was_narrow {
            self.collapsed = None;
        }
        self.widths.was_narrow = auto;
        let folded = self
            .collapsed
            .unwrap_or_else(|| Frame::narrow(size.width.as_f32()));
        let narrow = self.motion.disclosure("rail-width", folded);
        let f = Frame::sized(
            size.width.as_f32().max(data().minimum[0]),
            size.height.as_f32().max(data().minimum[1]),
            if self.page == 0 {
                detail
            } else {
                eremite_gpui::Disclosure { fraction: 0. }
            },
            narrow.fraction,
            self.widths.rail(size.width.as_f32()),
        )
        .for_page(self.page);
        if self.detail.is_some() || detail.fraction == 0. {
            self.drawer = self.detail;
        }
        #[cfg(any(test, feature = "snapshots"))]
        for progress in self.transfers.values_mut().filter(|_| self.live.is_none()) {
            running |= progress.advance(dt);
        }
        #[cfg(any(test, feature = "snapshots"))]
        {
            let playing = self.live.is_none()
                && self.page == MODELS
                && self.running
                && self.experts
                && w.is_visible()
                && !self.d.reduced;
            self.routes.advance(now, playing);
        }
        if matches!(self.page, LIBRARY | MODEL_FORM) {
            running |= self.inventory.advance(dt, self.d, now);
            running |= self.model_form.advance(dt, self.d, now);
        }
        if matches!(self.page, MODELS | SAVED) {
            running |= self
                .tabs
                .advance(f, self.tab_count(), self.model, self.d, dt, now);
        } else if matches!(self.page, TOOLS | APPEARANCE | LIBRARY | MODEL_FORM) {
            running |= self.tabs.advance_results(f, self.d, dt, now);
        }
        let room = ui().model_room(f.h);
        let active = self.model_source(self.model);
        let chat =
            self.page == SAVED || active.is_some_and(|i| self.library.entries[i].kind == "Chat");
        let rect = self
            .widths
            .text_rect(f.w, room - if chat { ui().band } else { 0. });
        if chat && self.canvas.reader_open && !self.experts && matches!(self.page, MODELS | SAVED) {
            if self.page == SAVED {
                self.load_saved_text(cx)
            } else {
                self.sync_reader(cx)
            }
            if self.text_ready() {
                self.reader.prepare(self.model, rect, w);
            }
        }
        running |= self.reader.advance(now, dt, self.d);
        self.paint.begin(self.d);
        let mut root = div()
            .id("server-window")
            .relative()
            .size_full()
            .overflow_hidden()
            .child(place(f.side, 0., f.width - f.side, f.height).bg(rgb(self.d.paper())))
            .track_focus(&self.focus)
            .font_family(self.typography.interface.clone())
            .text_size(px(ui().body))
            .line_height(px(self.d.content()))
            .text_color(rgb(self.colors.ink))
            .on_action(cx.listener(|s, _: &Exit, w, cx| {
                if s.live.is_some() {
                    cx.quit()
                } else {
                    w.remove_window()
                }
            }))
            .on_action(cx.listener(|s, _: &OpenSettings, w, cx| {
                s.go(SETTINGS);
                w.activate_window();
                cx.notify()
            }))
            .on_action(cx.listener(|s, _: &Hide, w, cx| {
                if s.live.is_none() {
                    w.remove_window();
                    return;
                }
                #[cfg(target_os = "macos")]
                eremite_app::appkit::hide_window(w, cx)
            }))
            .on_action(|_: &Next, w, cx| w.focus_next(cx))
            .on_action(|_: &Previous, w, cx| w.focus_prev(cx))
            .capture_key_down(cx.listener(move |s, e: &KeyDownEvent, w, cx| {
                let k = &e.keystroke;
                if s.filter_key(k.key.as_str(), cx) {
                    cx.stop_propagation();
                    return;
                }
                if s.tabs.open {
                    if s.picker_key(k.key.as_str(), cx) {
                        if !s.tabs.open {
                            w.focus(&s.focus, cx)
                        }
                        cx.stop_propagation();
                        cx.notify();
                    }
                    return;
                }
                if s.canvas.reader_open && matches!(s.page, MODELS | SAVED) {
                    let focused = s.find_text.read(cx).focus_handle(cx).is_focused(w);
                    if (k.modifiers.platform || k.modifiers.control) && k.key == "f" {
                        w.focus(&s.find_text.read(cx).focus_handle(cx), cx);
                        cx.stop_propagation();
                        return;
                    }
                    if (focused && k.key == "enter") || (k.modifiers.platform && k.key == "g") {
                        s.find_next(cx);
                        cx.notify();
                        cx.stop_propagation();
                        return;
                    }
                    if focused {
                        if k.key == "escape" {
                            w.focus(&s.focus, cx);
                            cx.stop_propagation()
                        }
                        return;
                    }
                }
                if ((chat && s.page == MODELS && s.running && !s.experts) || s.page == SAVED)
                    && s.canvas.key(k.key.as_str())
                {
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                if k.key == "escape" {
                    let dragging = s.appearance.slider.down();
                    s.escape();
                    if !dragging {
                        w.focus(&s.focus, cx);
                    }
                    cx.stop_propagation();
                    cx.notify()
                }
                if k.modifiers.platform || k.modifiers.control {
                    if chat
                        && s.canvas.reader_open
                        && matches!(s.page, MODELS | SAVED)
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
                if s.appearance.drag(e.position.x.as_f32()) {
                    cx.notify();
                    return;
                }
                if let Some(grab) = s.scroll.drag {
                    let top = e.position.y.as_f32() - grab;
                    let ratio = (f.h + s.scroll.max) / f.h;
                    s.scroll.axis =
                        eremite_gpui::motion::Spring::at((top * ratio).clamp(0., s.scroll.max));
                    cx.notify();
                    return;
                }
                if s.resize(e.position.x.as_f32(), f)
                    || s.inventory.drag(e.position.y.as_f32(), s.d)
                    || s.model_form.drag(e.position.y.as_f32(), s.d)
                {
                    cx.notify();
                    return;
                }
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
            .capture_any_mouse_up(cx.listener(|s, e: &gpui::MouseUpEvent, _, cx| {
                if s.appearance.release(e.position.x.as_f32()) {
                    s.save_appearance();
                    cx.notify();
                }
                if s.tabs.scroll.drag.is_some()
                    || s.scroll.drag.is_some()
                    || s.inventory.scroll.drag.is_some()
                    || s.model_form.scroll.drag.is_some()
                    || s.tabs.results.drag.is_some()
                {
                    cx.notify()
                }
                s.release_pointer()
            }))
            .on_mouse_up_out(
                gpui::MouseButton::Left,
                cx.listener(|s, _, _, _| s.release_pointer()),
            )
            .child(self.rail(f, cx))
            .child(Divider::handle(
                [f.side - ui().unit, 0., 2. * ui().unit, f.height],
                "Resize sidebar",
                move |s, x| s.widths.dragging = Some(Resize::Sidebar(Divider::grab(x, f.side))),
                cx,
            ))
            .child(self.header(f, w.scale_factor(), cx));
        let destination = destination(self.page);
        let panels = self
            .motion
            .panels("navigation", Axis::Vertical, destination);
        let mut height = 0.;
        // The top and bottom insets move with the page. The viewport begins at the divider.
        let m = ui();
        let viewport_height = f.content_bottom() - m.nav_top;
        let mut readings = None;
        let pages = panels.paint([0., 0., f.w, viewport_height], |key| {
            let (content, full) = match key {
                0..=MODELS if !self.running => self.offline(f, w, cx),
                0 => self.overview(f, cx),
                1 => {
                    let (map, status) = replay::measure(f, || self.memory(f.w, f.h, w, cx));
                    if key == destination {
                        readings = status;
                    }
                    (map, f.h)
                }
                2 => self.history_page(f.w, w, cx),
                MODELS | SAVED => self.models(f.w, f.h, w, cx),
                LIBRARY => replay::time_library(|| self.catalog(f.w, f.h, w, cx)),
                APPEARANCE => self.appearance_page(f, w, cx),
                _ => self.settings(key, None, f.w, w, cx),
            };
            let offset = if key == destination {
                height = full;
                running |= self
                    .scroll
                    .advance((0., (full - f.h).max(0.)), dt, self.d, now);
                self.scroll.position()
            } else {
                self.offsets[key]
            };
            place(0., m.margin - offset, f.w, full.max(f.h)).child(content)
        });
        if let Some(at) = self
            .scroll
            .wake_up()
            .into_iter()
            .chain(self.inventory.scroll.wake_up())
            .chain(self.model_form.scroll.wake_up())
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
            place(f.x, m.nav_top, f.w, viewport_height)
                .child(place(0., m.margin, f.w, f.h).children(replay::watch("frame-end")))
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
        if self.scroll.position() > 0. && self.appearance.edge != ScrollEdge::Line {
            root = root.child(
                self.appearance
                    .edge
                    .paint(
                        [f.side, m.nav_top, f.width - f.side, m.edge_depth()],
                        self.d.paper(),
                        self.colors.rule_color,
                        w.scale_factor(),
                    )
                    .children(replay::watch("page-edge")),
            );
        }
        if self.scroll.max > 0. {
            let h = f.h * f.h / height;
            let width = ui().unit;
            let end = f.x + f.w;
            let right = if f.split && self.drawer.is_some() {
                f.drawer[0]
            } else {
                f.width
            };
            let x = end + (right - end - width) / 2.;
            root = root.child(eremite_gpui::viewport::edge(
                [x, f.y, width, f.h],
                |s| &mut s.scroll,
                cx,
            ));
            let opacity = self.scroll.indicator();
            if opacity > 0. {
                let y = (f.h - h) * self.scroll.position() / self.scroll.max;
                root = root.child(
                    place(x, f.y + y, width, h)
                        .rounded_full()
                        .bg(rgb(self.colors.faint))
                        .opacity(eremite_gpui::viewport::THUMB_OPACITY * opacity)
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |s, e: &MouseDownEvent, _, cx| {
                                s.scroll.drag = Some(e.position.y.as_f32() - y);
                                cx.stop_propagation();
                                cx.notify()
                            }),
                        ),
                );
            }
        }
        if let Some(id) = self
            .drawer
            .filter(|_| self.page == 0 && (self.running || self.live.is_none()))
        {
            root = root.child(self.inspector(f, id, detail.fraction, cx))
        }
        if f.has_actions() {
            root = root.child(
                self.page_actions(f, w.scale_factor(), cx)
                    .children(readings),
            );
        }
        if let Some(message) = &self.message {
            let m = ui();
            let width = (self
                .typography
                .width(w, message, m.body, FontWeight::NORMAL)
                + 2. * m.margin)
                .min(f.w);
            let notice = self
                .paint
                .wash(
                    [
                        f.x + (f.w - width) / 2.,
                        f.content_bottom() - m.group_header - m.margin,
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
        if matches!(
            self.page,
            MODELS | SAVED | TOOLS | APPEARANCE | LIBRARY | MODEL_FORM
        ) {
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
/// Native backdrop for the translucent portion of the window.
fn window_background() -> gpui::WindowBackgroundAppearance {
    if cfg!(target_os = "macos") {
        gpui::WindowBackgroundAppearance::Blurred
    } else {
        gpui::WindowBackgroundAppearance::Opaque
    }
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
/// A download runs in a separate cancellable process and never creates a window.
fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args().collect();
    if eremite_app::download::find_download_argument(&args).is_some() {
        return eremite_app::download::run_download(&args);
    }
    let scan = args.iter().any(|s| s == "--inventory");
    let mode = args
        .iter()
        .find(|s| {
            s.starts_with("--")
                && (s.ends_with("-check")
                    || s.as_str() == "--smoke"
                    || s.as_str() == "--many-models")
        })
        .cloned()
        .unwrap_or_default();
    if !mode.is_empty() && !cfg!(feature = "snapshots") {
        eprintln!("Window checks require a snapshots build.");
        return std::process::ExitCode::FAILURE;
    }
    let saved_check = mode == "--saved-states-check";
    #[cfg(feature = "snapshots")]
    if saved_check && !replay::saved_states::isolated(&args) {
        eprintln!("Use make app-wired-test with a private fixture directory.");
        return std::process::ExitCode::FAILURE;
    }
    let check = mode == "--live-check" || saved_check;
    let many = mode == "--many-models";
    let empty = mode == "--empty-check";
    let timing = mode == "--library-check";
    let smoke = !mode.is_empty() && !many && !check;
    let isolated = smoke || many || scan;
    if check && (!args.contains(&"--config".to_owned()) || !args.contains(&"--log".to_owned())) {
        eprintln!("An isolated live check requires --config and --log");
        return std::process::ExitCode::FAILURE;
    }
    let live = if isolated {
        None
    } else {
        match live::Live::open(&args) {
            Ok(l) => Some(l),
            Err(e) => {
                eprintln!("{e}");
                return std::process::ExitCode::FAILURE;
            }
        }
    };
    // Inventory uses the configured folders without first-run writes or a connection.
    let config = if scan {
        eremite_app::connection::find_settings_path(&args)
    } else {
        live.as_ref().map(|l| l.path.clone())
    };
    let path = match desktop::models_folder(&args, config.as_deref()) {
        Ok(folder) => folder,
        Err(e) => {
            eprintln!("{e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let store = config
        .filter(|_| !check)
        .map(|path| desktop::Store::open(path.with_file_name("desktop.json")));
    let explicit = eremite_app::catalog::find_models_argument(&args).is_some();
    let library = if empty {
        Library {
            index: Default::default(),
            folders: vec![path.clone()],
            root: path,
            entries: Vec::new(),
            error: None,
        }
    } else if let Some(Ok(store)) = &store {
        store.library(path, explicit)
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
        return std::process::ExitCode::SUCCESS;
    }
    let small = args.iter().any(|s| s == "--compact");
    let [width, height] = if small { data().compact } else { data().window };
    let app = gpui_platform::application().with_quit_mode(QuitMode::LastWindowClosed);
    if !isolated && !check {
        app.on_reopen(native::reopen);
    }
    app.run(move |cx| {
        sync_appearance(cx, design().dark());
        cx.bind_keys([
            KeyBinding::new("cmd-q", Exit, None),
            KeyBinding::new("cmd-w", Hide, None),
            KeyBinding::new("cmd-,", OpenSettings, None),
            KeyBinding::new("ctrl-q", Exit, None),
            KeyBinding::new("tab", Next, None),
            KeyBinding::new("shift-tab", Previous, None),
        ]);
        let bounds = Bounds::centered(None, size(px(width), px(height)), cx);
        let opening = cx.open_window(
            WindowOptions {
                titlebar: Some(window_chrome()),
                window_background: window_background(),
                app_owns_titlebar_drag: true,
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(data().minimum[0]), px(data().minimum[1]))),
                focus: !smoke || timing,
                ..Default::default()
            },
            move |w, cx| {
                let view = cx.new(|cx| {
                    let mut desktop = Desktop::new(library, smoke || check, w, cx);
                    if let Some(settings) = store {
                        desktop.attach_store(settings, w, cx);
                    }
                    if let Some(l) = live {
                        desktop.connect(l, w, cx, check)
                    }
                    #[cfg(any(test, feature = "snapshots"))]
                    if many && !smoke {
                        desktop.tabs.samples = true;
                        desktop.go(MODELS);
                    }
                    desktop
                });
                if check {
                    #[cfg(feature = "snapshots")]
                    if saved_check {
                        replay::saved_states::start(view.clone(), w);
                    } else {
                        replay::live_check(view.clone(), w, cx);
                    }
                } else if !isolated {
                    native::configure(&view, w, cx);
                }
                if timing {
                    cx.activate(true)
                }
                if smoke {
                    #[cfg(feature = "snapshots")]
                    replay::start(view.clone(), mode, small, w);
                } else {
                    cx.activate(true)
                }
                view
            },
        );
        cx.spawn(async move |cx| {
            if let Err(e) = opening.await {
                eprintln!("Could not open Eremite: {e}");
                cx.update(|cx| cx.quit());
            }
        })
        .detach();
    });
    #[cfg(feature = "snapshots")]
    if saved_check && !replay::saved_states::completed() {
        eprintln!("Saved states replay did not complete.");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
