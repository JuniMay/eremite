//! Interaction checks stay inside one preview window.
use super::*;
pub(super) mod saved_states;
use gpui::{Keystroke, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, PlatformInput};

/// Dispatch one isolated replay. No check uses the live endpoint.
pub(super) fn start(v: Entity<Desktop>, mode: String, small: bool, w: &mut Window) {
    w.on_next_frame(move |w, cx| {
        let now = Instant::now();
        match mode.as_str() {
            "--edges-check" => edges(v, 0, now, w, cx),
            "--choice-check" => choices(v, 0, now, w, cx),
            "--layout-check" => layout_check(v, 0, now, w, cx),
            "--sidebar-check" => sidebar(v, 0, now, w, cx),
            "--scale-check" => scale(v, 0, now, false, w, cx),
            "--library-check" => {
                w.activate_window();
                scale(v, 0, now, true, w, cx)
            }
            "--kv-check" => cache(v, 0, now, w, cx),
            "--resize-check" => resize(v, 0, now, w, cx),
            "--visual-check" => polish(v, 0, now, w, cx),
            "--empty-check" => empty(v, 0, now, w, cx),
            "--review-check" => review(v, 0, now, small, w, cx),
            "--motion-check" => observe(v, 0, now, w, cx),
            "--smoke" => run(v, 0, now, small, w, cx),
            other => panic!("Unknown window check {other}"),
        }
    })
}
/// Send a pointer event through the normal window event dispatcher.
fn mouse(phase: u8, x: f32, y: f32, w: &mut Window, cx: &mut App) {
    let position = point(px(x), px(y));
    let button = MouseButton::Left;
    let modifiers = Default::default();
    w.dispatch_event(
        match phase {
            0 => PlatformInput::MouseDown(MouseDownEvent {
                button,
                position,
                modifiers,
                click_count: 1,
                first_mouse: false,
            }),
            1 => PlatformInput::MouseMove(MouseMoveEvent {
                position,
                modifiers,
                pressed_button: Some(button),
            }),
            _ => PlatformInput::MouseUp(MouseUpEvent {
                button,
                position,
                modifiers,
                click_count: 1,
            }),
        },
        cx,
    );
}
/// Click without ever moving the system pointer.
fn click(x: f32, y: f32, w: &mut Window, cx: &mut App) {
    mouse(0, x, y, w, cx);
    mouse(2, x, y, w, cx);
}
/// Exercise keyboard cancellation.
fn escape(w: &mut Window, cx: &mut App) {
    key_down("escape", w, cx);
}
/// Route an unmodified key through the focused element.
fn key_down(key: &str, w: &mut Window, cx: &mut App) {
    w.dispatch_event(
        PlatformInput::KeyDown(KeyDownEvent {
            keystroke: Keystroke {
                key: key.into(),
                key_char: None,
                modifiers: Default::default(),
            },
            is_held: false,
            prefer_character_input: false,
        }),
        cx,
    );
}
/// Select a footer control by its center in either sidebar layout.
fn tap_footer(f: Frame, i: usize, w: &mut Window, cx: &mut App) {
    let [x, y, width, height] = f.footer()[i];
    click(x + width / 2., y + height / 2., w, cx)
}
/// Center a pointer in the matching navigation item at either window size.
fn nav_y(i: usize) -> f32 {
    ui().nav_top + ui().margin + i as f32 * ui().row + ui().shell / 2.
}
/// Center of the first checkpoint below its family header.
fn inventory_y(f: Frame) -> f32 {
    let m = ui();
    f.y + m.band + m.small + m.row + m.choice_height() / 2.
}
/// Open the inventory picker through its real target and use keyboard navigation.
fn filter_to(f: Frame, choice: usize, w: &mut Window, cx: &mut App) {
    let m = ui();
    click(
        f.x + m.library_width(f.w) - m.line,
        f.y + m.control / 2.,
        w,
        cx,
    );
    for key in std::iter::once("home")
        .chain(std::iter::repeat_n("down", choice))
        .chain(["enter"])
    {
        w.dispatch_keystroke(Keystroke::parse(key).unwrap(), cx);
    }
}
/// Center of one destination in the Settings disclosure above the footer.
fn settings_y(f: Frame, page: usize) -> f32 {
    let row = SETTINGS_PAGES
        .iter()
        .position(|p| *p == page)
        .expect("settings page");
    let m = ui();
    f.footer()[2][1] - m.small - (SETTINGS_PAGES.len() - row) as f32 * m.row + m.unit + m.shell / 2.
}
/// The first download sits below the tabs and the checkpoint metadata.
fn transfer_y(f: Frame) -> f32 {
    let m = ui();
    f.y + m.band + m.summary_height() + m.margin + 1.5 * m.part_row
}
/// Open a checkpoint already active in the sample without using catalog sort order.
fn edit_active(view: &Entity<Desktop>, cx: &mut App) {
    view.update(cx, |s, cx| {
        let index = *s.active.first().expect("active fixture");
        s.choose_entry(index);
        s.go(6);
        cx.notify()
    });
}
/// Capture the rendered window and require distinct text and background in the active tab.
#[cfg(feature = "snapshots")]
fn snapshot(name: &str, small: bool, w: &Window) {
    let im = w.render_to_image().expect("preview");
    let prefix = if small { "compact-" } else { "" };
    im.save(format!("build/gpui-server-{prefix}{name}.png"))
        .expect("write in-process preview");
    let at = |v: f32| (v * w.scale_factor()).round() as u32;
    let viewport = w.viewport_size();
    let f = Frame::new(viewport.width.as_f32(), viewport.height.as_f32(), false);
    let m = ui();
    if matches!(name, "detail" | "side-reader") {
        // Measure the outside of both panels at the same depths into the curve.
        let top = if name == "detail" {
            f.y
        } else {
            f.y + 2. * m.band
        };
        let left = at(f.x);
        let right = at(f.width - m.margin) - 1;
        for depth in [1, at(m.unit / 2.), at(m.unit)] {
            let y = at(top) + depth;
            let start = |x: u32| im.get_pixel(x, y)[1] < 245;
            let mut span = 0..at(m.control);
            let a = span.clone().find(|i| start(left + i)).expect("left border");
            let b = span.find(|i| start(right - i)).expect("right border");
            println!("{name} corner at {depth}px: left {a}, right {b}");
            verify(a.abs_diff(b) <= 2, "left and right pane corners match");
        }
    }
    if matches!(name, "initial-cache" | "side-reader" | "model-picker") {
        // Locate both strokes along the top and along the diagonal. The thin
        // strokes may share a boundary pixel, so allow one sample per edge.
        let search = name == "model-picker";
        let x = at(f.x + f.w - if search { (m.row * 10.).min(f.w) } else { 0. });
        let y = at(f.y + if search { m.band } else { 2. * m.band });
        let measure = |diagonal: bool| {
            let brightness = |i: &u32| {
                let column = if diagonal {
                    *i
                } else {
                    at(m.margin + m.control / 2.)
                };
                im.get_pixel(if search { x + column } else { x - 1 - column }, y + i)[1]
            };
            let outer = (0..at(m.margin)).min_by_key(brightness).unwrap();
            let inner = (at(m.margin)..at(m.margin + m.line / 4.))
                .min_by_key(brightness)
                .unwrap();
            (inner - outer) as f32 / w.scale_factor()
                * if diagonal {
                    std::f32::consts::SQRT_2
                } else {
                    1.
                }
        };
        let (straight, bend) = (measure(false), measure(true));
        println!("{name} top {straight:.2} diagonal {bend:.2}");
        verify(
            (straight - m.margin).abs() <= 1. / w.scale_factor()
                && (bend - straight).abs() <= 2. / w.scale_factor(),
            "consistent clearance along the curve",
        );
    }
    if name == "settings" {
        // Measure the rendered field interiors. Ignore thin separators between controls.
        let edge = at(f.x + f.w - m.margin);
        let mut runs = Vec::new();
        let (mut width, mut height) = (0u32, 0u32);
        for y in at(f.y + m.group_header)..at(f.y + m.group_header + 4. * m.band) {
            let mut p = edge - at(m.small);
            while p > 0 && im.get_pixel(p, y)[1] < 251 {
                p -= 1
            }
            if edge - p > at(m.control) {
                width = width.max(edge - p);
                height += 1;
            } else {
                if height > at(m.small) {
                    runs.push((width, height));
                }
                (width, height) = (0, 0);
            }
        }
        assert!(
            runs.len() >= 3,
            "Address, port and file should be visible: {runs:?}"
        );
        let (address, port, file) = (runs[0], runs[1], runs[2]);
        if port.0 > at(m.control * 4.)
            || port.0 >= address.0
            || address.0 >= file.0
            || file.0 > at(m.control * 9.)
            || runs[..3].iter().any(|r| r.1 > at(m.line + 1.))
        {
            eprintln!(
                "Expected compact inputs by value type, measured {runs:?} at {}x",
                w.scale_factor()
            );
            std::process::exit(1)
        }
    }
    if name == "logs" {
        // The last record must have a visible timestamp, even on the smaller viewport.
        let last = f.y
            + m.band
            + m.group_header
            + (simulation::samples().log.len() as f32 - 0.5) * m.control;
        let start = f.x + m.margin;
        let visible = (at(last)..at(last + m.small))
            .any(|y| (at(start)..at(start + 2. * m.control)).any(|x| im.get_pixel(x, y)[1] < 190));
        if !visible {
            eprintln!("The last log timestamp is clipped");
            std::process::exit(1)
        }
    }
    if matches!(
        name,
        "overview" | "settings" | "dark-settings" | "toggle-spacing"
    ) {
        // A hover surface must never control the visibility of its icon.
        for (label, [x, y, width, height]) in ["navigation", "theme", "status"]
            .into_iter()
            .zip(f.footer())
        {
            let paper = im.get_pixel(at(m.unit), at(y + height / 2.))[0];
            let visible = (at(y)..at(y + height)).any(|row| {
                (at(x)..at(x + width)).any(|col| im.get_pixel(col, row)[0].abs_diff(paper) > 60)
            });
            verify(visible, &format!("{label} is visible in the {name} footer"));
        }
    }
    if name == "overview" && !small {
        let (mut low, mut high) = (255u8, 0u8);
        for y in at(nav_y(0) - ui().small)..at(nav_y(0) + ui().small) {
            for x in at(ui().row + ui().small)..at(data().sidebar - ui().margin) {
                let p = im.get_pixel(x, y)[1];
                low = low.min(p);
                high = high.max(p);
            }
        }
        if high - low < 130 {
            eprintln!("Selected navigation text has insufficient contrast: {low}..{high}");
            std::process::exit(1)
        }
    }
}
/// Exercise tab selection, details, library, models and settings.
pub(super) fn run(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    small: bool,
    w: &mut Window,
    cx: &mut App,
) {
    if since.elapsed().as_millis() < 390 {
        w.on_next_frame(move |w, cx| run(view, step, since, small, w, cx));
        return;
    }
    smoke_step(&view, step, small, w, cx, |name, window| {
        snapshot(name, small, window)
    });
    if step == 29 {
        println!(
            "Dashboard, details, section navigation, model views, settings and fixed grid passed"
        );
        w.remove_window();
    } else {
        w.on_next_frame(move |w, cx| run(view, step + 1, Instant::now(), small, w, cx));
    }
}
/// Dispatch the same deterministic input sequence in an isolated mock or a preview.
pub(super) fn smoke_step(
    view: &Entity<Desktop>,
    step: usize,
    small: bool,
    w: &mut Window,
    cx: &mut App,
    shot: impl Fn(&str, &Window),
) {
    let s = view.read(cx);
    let size = w.viewport_size();
    let f = Frame::new(
        size.width.as_f32(),
        size.height.as_f32(),
        s.detail.is_some(),
    );
    let end = f.width - (f.x - f.side);
    let nav = |i: usize, w: &mut Window, cx: &mut App| click(35., nav_y(i), w, cx);
    let pass = |ok: bool, what: &str| assert!(ok, "Step {step} failed: {what}");
    match step {
        0 => {
            pass(
                Dashboard::new(f.w, f.h).cells.len() == 8 && s.scroll.max == 0.,
                "dashboard fits without scrolling",
            );
            shot("overview", w);
            click(f.x + 70., f.y + 62., w, cx);
        }
        1 => {
            pass(s.detail == Some(THROUGHPUT), "detail");
            pass(
                f.split != small,
                "side panel on desktop and overlay on compact",
            );
            shot("detail", w);
            click(
                f.drawer[0] + f.drawer[2] / 2.,
                f.y + f.h - ui().small - ui().control / 2.,
                w,
                cx,
            );
        }
        2 => {
            pass(s.page == 2, "history jump");
            shot("history", w);
            click(f.x + 180., f.y + 16., w, cx);
        }
        3 => {
            pass(s.logs, "log filter");
            shot("logs", w);
            nav(1, w, cx);
        }
        4 => {
            pass(s.page == 1, "memory");
            shot("memory", w);
            nav(3, w, cx);
        }
        5 => {
            pass(s.page == 3, "models");
            shot("sessions", w);
            click(f.x + 159., f.y + ui().band + ui().control / 2., w, cx);
        }
        6 => {
            pass(s.experts, "expert view");
            shot("experts", w);
            click(
                f.x + 5. * ui().row + ui().gap + ui().control / 2.,
                f.y + 18.,
                w,
                cx,
            );
        }
        7 => {
            pass(s.model == 1, "media jobs");
            shot("jobs", w);
            shortcut("5", w, cx);
        }
        8 => {
            pass(s.page == 4, "library");
            shot("library", w);
            click(f.x + 110., inventory_y(f), w, cx);
        }
        9 => {
            pass(s.selected.is_some(), "selected checkpoint");
            shot("parts", w);
            shortcut(",", w, cx);
        }
        10 => {
            pass(s.page == SETTINGS && s.settings_open, "server settings");
            shot("settings", w);
            edit_active(view, cx);
        }
        11 => {
            pass(s.page == 6, "model settings");
            shot("model-settings", w);
            click(ui().line, settings_y(f, 7), w, cx);
        }
        12 => {
            pass(s.page == 7, "tool settings");
            shot("tools", w);
            click(ui().line, settings_y(f, 8), w, cx);
        }
        13 => {
            pass(s.page == 8, "client settings");
            shot("clients", w);
            escape(w, cx);
        }
        14 => {
            pass(
                s.page == 3,
                "return to model activity after leaving settings",
            );
            nav(0, w, cx);
        }
        15 => {
            pass(
                s.page == 0 && w.focused(cx).is_some(),
                "return to fixed dashboard",
            );
            click(
                end - ui().wide_action() / 2.,
                f.height - ui().action_band() / 2.,
                w,
                cx,
            );
        }
        16 => {
            pass(s.stop_armed && s.running, "confirm stop");
            click(
                end - ui().wide_action() / 2.,
                f.height - ui().action_band() / 2.,
                w,
                cx,
            );
        }
        17 => {
            pass(!s.running, "simulate stop");
            shot("stopped", w);
            click(
                end - ui().wide_action() / 2.,
                f.height - ui().action_band() / 2.,
                w,
                cx,
            );
        }
        18 => {
            pass(s.running, "start preview");
            shortcut(",", w, cx);
        }
        19 => {
            pass(s.page == SETTINGS, "settings after restart");
            edit_active(view, cx);
        }
        20 => {
            pass(s.page == 6, "model edit");
            if s.configured.is_some() {
                click(
                    f.x + f.w - 36.,
                    f.y + ui().band + ui().group_header + ui().row / 2.,
                    w,
                    cx,
                );
            }
        }
        21 => {
            shot("service", w);
            click(
                end - ui().wide_action() / 2.,
                f.height - ui().action_band() / 2.,
                w,
                cx,
            );
        }
        22 => {
            if let Some(configured) = s.configured {
                pass(
                    !s.active.contains(&configured),
                    "in-memory Serve switch and simulated restart",
                );
            }
            escape(w, cx);
        }
        23 => {
            pass(s.page == 6 && s.message.is_none(), "dismiss restart notice");
            nav(0, w, cx);
        }
        24 => {
            pass(s.page == 0, "return to server");
            shortcut("5", w, cx);
        }
        25 => {
            filter_to(f, 4, w, cx);
        }
        26 => {
            pass(s.filter == 4, "missing parts filter");
            shot("missing", w);
            click(f.x + 130., inventory_y(f), w, cx);
        }
        27 => {
            shot("download", w);
            if let Some(i) = s.selected
                && s.library.entries[i].downloadable()
            {
                click(
                    f.x + f.w - ui().margin - 1.5 * ui().row,
                    transfer_y(f),
                    w,
                    cx,
                );
            }
        }
        28 => {
            if let Some(i) = s.selected
                && s.library.entries[i].downloadable()
                && s.library.entries[i].parts[0].state != Presence::Present
            {
                pass(!s.transfers.is_empty(), "simulated download");
                shot("transfer", w);
            }
            click(end - 44., f.y / 2., w, cx);
        }

        29 => {
            pass(s.page == 4 && s.filter == 4, "refresh preserves filter");
            pass(FAILURES.get() == 0, "matching pane outlines");
        }
        _ => unreachable!(),
    }
}

/// One frame of position observations for a replayed control.
type SamplesByControl = Vec<(&'static str, [f32; 2])>;
thread_local! {
    /// Last recorded intermediate frame in this replay.
    #[cfg(feature="snapshots")]
    static CAPTURED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Last step observed at the pause boundary.
    static PAUSED:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};
    /// Count failed travel checks so every route gets exercised.
    static FAILURES:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};
    /// Collect actual painted origins only while a scripted transition is running.
    static OBSERVED:std::cell::RefCell<Option<SamplesByControl>>=const{std::cell::RefCell::new(None)};
}
/// Collect painted coordinates inside a GPUI test window without taking a screenshot.
#[cfg(test)]
pub(super) fn mock_positions(cx: &mut gpui::VisualTestContext) -> SamplesByControl {
    OBSERVED.with(|v| *v.borrow_mut() = Some(Vec::new()));
    cx.update(|w, cx| {
        w.refresh();
        w.draw(cx).clear(cx)
    });
    OBSERVED.with(|v| v.borrow_mut().take().unwrap())
}
/// Name of the second corner for measurements that need a complete rectangle.
fn measured_end(name: &str) -> Option<&'static str> {
    Some(match name {
        "library-tabs" => "library-tabs-end",
        "memory-readings" => "memory-readings-end",
        "memory-label" => "memory-bottom",
        "lookup-input" => "lookup-end",
        "context-input" => "context-end",
        "transparency" => "transparency-end",
        "optional-editor" => "optional-end",
        "part-card" => "part-end",
        "part-action" => "part-action-end",
        "startup-card" => "startup-end",
        "startup-action" => "startup-action-end",
        "circle" => "circle-end",
        "column" => "column-end",
        "last-setting" => "editor-end",
        "settings-card" => "card-end",
        "library-edge" => "library-end",
        "entry-hover" => "hover-end",
        "page-action" => "action-end",
        "reset-tag" => "reset-tag-end",
        "tag-card" => "tag-card-end",
        "tag-details" => "tag-details-end",
        "tag-picker" => "tag-picker-end",
        "tag-menu" => "tag-menu-end",
        "tag-option" => "tag-option-end",
        "tag-owner" => "tag-owner-end",
        "reader-action" => "reader-action-end",
        "header-action" => "header-end",
        "theme-action" => "theme-end",
        "status-dot" => "status-end",
        "go-settings" => "settings-end",
        "frame-end" => "page-end",
        _ => return None,
    })
}

/// A transparent measurement of the element's on-screen position.
pub(super) fn watch(name: &'static str) -> Option<impl IntoElement> {
    let document = name == "transcript" && saved_states::recording();
    (document || OBSERVED.with_borrow(Option::is_some)).then(|| {
        gpui::canvas(
            |_, _, _| (),
            move |b, _, window, _| {
                if document {
                    saved_states::record(("transcript", 0), SharedString::default(), b);
                }
                OBSERVED.with(|v| {
                    if let Some(entries) = v.borrow_mut().as_mut() {
                        // A one-point witness inherits the text's alpha in synthetic windows.
                        #[cfg(test)]
                        if name == "model-folder-path" {
                            window.paint_quad(gpui::fill(
                                Bounds::new(b.origin, size(px(1.), px(1.))),
                                rgb(0x232323),
                            ));
                        }
                        if matches!(name, "settings-card" | "entry-hover") {
                            let clip = window.content_mask().bounds;
                            entries.push((
                                "visible-clip",
                                [clip.top().as_f32(), clip.bottom().as_f32()],
                            ));
                        }
                        let [left, top, right, bottom] =
                            [b.left(), b.top(), b.right(), b.bottom()].map(|p| p.as_f32());
                        if let Some(end) = measured_end(name) {
                            entries.push((end, [right, bottom]));
                        }
                        if matches!(
                            name,
                            "transcript"
                                | "dashboard-number"
                                | "cache-tag"
                                | "tag-owner"
                                | "tag-hint"
                                | "path-value"
                                | "lookup-input"
                                | "context-input"
                                | "model-folder-path"
                        ) && matches!(
                            window.text_style().font().family.as_ref(),
                            "Menlo"
                                | "SF Mono"
                                | "Consolas"
                                | "DejaVu Sans Mono"
                                | "Liberation Mono"
                                | "monospace"
                        ) {
                            entries.push(("monospaced", [left, top]));
                        }
                        match name {
                            "part-content" => entries.push(("part-limit", [right, top])),
                            "rail-origin" => entries.push(("rail-end", [right, top])),
                            "tree-action" => entries.push(("tree-end", [right, top])),
                            _ => {}
                        }
                        let position = match name {
                            "last-setting" | "settings-card" | "transfer-row"
                            | "transfer-button" => [top, bottom],
                            _ => [left, top],
                        };
                        entries.push((name, position));
                    }
                });
            },
        )
        .absolute()
        .inset_0()
    })
}
/// Navigate using the live controls and report travel during the whole settling interval.
pub(super) fn observe(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    let s = view.read(cx);
    let size = w.viewport_size();
    let f = Frame::new(size.width.as_f32(), size.height.as_f32(), false);
    let settling = s.d[eremite_gpui::Param::Settle] / 1000.;
    #[cfg(feature = "snapshots")]
    if matches!(step, 1 | 3 | 6 | 7 | 9)
        && since.elapsed().as_secs_f32() > settling / 3.
        && CAPTURED.with(|id| id.replace(step) != step)
    {
        snapshot(&format!("motion-{step}"), f.side < data().sidebar, w);
    }
    if since.elapsed().as_secs_f32() < settling * 3. {
        w.on_next_frame(move |w, cx| observe(view, step, since, w, cx));
        return;
    }
    let samples = OBSERVED.with(|v| v.borrow_mut().replace(Vec::new()).unwrap_or_default());
    let check = match step {
        1 => Some(("memory", 1, 1.)),
        3 => Some(("busy", 0, 1.)),
        4 => Some(("log", 0, 1.)),
        6 => Some(("experts", 0, 1.)),
        7 => Some(("jobs", 0, 1.)),
        9 => Some(("second", 1, 1.)),
        10 => Some(("second", 1, -1.)),
        11 => Some(("memory", 1, -1.)),
        13 => Some(("busy", 0, -1.)),
        14 => Some(("decode", 0, -1.)),
        // Returning to the first model sends the outgoing jobs panel to the right.
        16 => Some(("jobs", 0, -1.)),
        _ => None,
    };
    if let Some((label, dimension, direction)) = check {
        let mut trace: Vec<_> = samples
            .iter()
            .filter(|(k, _)| *k == label)
            .map(|(_, p)| p[dimension])
            .collect();
        trace.dedup_by(|a, b| (*a - *b).abs() < 0.25);
        let span = trace
            .first()
            .zip(trace.last())
            .map_or(0., |(a, b)| (a - b) * direction);
        // Require a real intermediate frame and motion in the selected direction.
        let ok = trace.len() >= 3
            && span > 10.
            && trace.windows(2).all(|p| (p[0] - p[1]) * direction >= -0.5);
        if !ok {
            FAILURES.with(|n| n.set(n.get() + 1));
        }
        println!(
            "{step} {label}: {} positions, {span:.1} pt in requested direction, passed {ok}",
            trace.len()
        );
    }
    let (x, y) = match step {
        0 | 10 => (35., nav_y(1)),
        1 => (35., nav_y(2)),
        2 => (
            f.x + 157.,
            f.y + ui().band + data().space + ui().control / 2.,
        ),
        3 => (f.x + 180., f.y + 16.),
        4 => (35., nav_y(3)),
        5 => (f.x + 160., f.y + ui().band + ui().control / 2.),
        6 => (
            f.x + 5. * ui().row + ui().gap + ui().control / 2.,
            f.y + 18.,
        ),
        7 => (0., 0.),
        8 | 9 => (f.x + ui().row, f.y + ui().band + ui().small + ui().row / 2.),
        11 => (35., nav_y(2)),
        12 => (f.x + 55., f.y + ui().control / 2.),
        13 => (
            f.x + 65.,
            f.y + ui().band + data().space + ui().control / 2.,
        ),
        14 => (35., nav_y(3)),
        15 => (f.x + ui().margin, f.y + ui().control / 2.),
        _ => {
            let failed = FAILURES.with(|n| n.get());
            if failed > 0 {
                eprintln!("{failed} transition checks failed");
                std::process::exit(1)
            }
            w.remove_window();
            return;
        }
    };
    if step == 7 {
        shortcut("5", w, cx)
    } else {
        click(x, y, w, cx)
    }
    w.on_next_frame(move |w, cx| observe(view, step + 1, Instant::now(), w, cx));
}

#[cfg(feature = "snapshots")]
thread_local! {
    /// Prior in-process image used to detect changes in the expert grid.
    static EXPERT_FRAME:std::cell::RefCell<Option<Vec<u8>>>=const{std::cell::RefCell::new(None)};
}
/// Check the visible content, including intermediate frames and nested wheel movement.
pub(super) fn review(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    small: bool,
    w: &mut Window,
    cx: &mut App,
) {
    let s = view.read(cx);
    if since.elapsed().as_secs_f32() < s.d[eremite_gpui::Param::Settle] * 3. / 1000. {
        w.on_next_frame(move |w, cx| review(view, step, since, small, w, cx));
        return;
    }
    let size = w.viewport_size();
    let f = Frame::new(size.width.as_f32(), size.height.as_f32(), false);
    let samples = OBSERVED.with(|v| v.borrow_mut().replace(Vec::new()).unwrap_or_default());
    let check = |ok: bool, what: &str| {
        if !ok {
            FAILURES.with(|n| n.set(n.get() + 1));
        }
        println!("{} {what}", if ok { "PASS" } else { "FAIL" });
    };
    let capture = |_label: &str, _window: &Window| {
        #[cfg(feature = "snapshots")]
        snapshot(_label, small, _window);
    };
    let nav = |i, w: &mut Window, cx: &mut App| click(35., nav_y(i), w, cx);
    let controls_y = f.y + 2. * ui().band + ui().small + ui().control / 2.;
    let right = f.x + f.w - ui().margin;
    let button = ui().short_action();
    match step {
        0 => click(f.x + ui().row, f.y + ui().row, w, cx),
        1 | 2 => {
            if !small {
                let mut xs: Vec<_> = samples
                    .iter()
                    .filter(|(name, _)| *name == "column")
                    .map(|(_, p)| p[0])
                    .collect();
                xs.dedup_by(|a, b| (*a - *b).abs() < 0.25);
                let sign = if step == 1 { 1. } else { -1. };
                check(
                    xs.len() > 2 && xs.windows(2).all(|p| (p[0] - p[1]) * sign > 0.),
                    "dashboard column travels with drawer",
                );
            }
            if step == 1 {
                escape(w, cx)
            } else {
                nav(1, w, cx)
            }
        }
        3 => {
            // Compare tiles within a single frame, excluding travel of the parent page.
            let end = samples
                .iter()
                .rposition(|(name, _)| *name == "memory")
                .expect("memory root");
            let ys: Vec<_> = samples[end..]
                .iter()
                .filter(|(name, _)| *name == "allocation")
                .map(|(_, p)| p[1])
                .collect();
            let row = ys.iter().copied().reduce(f32::min).unwrap_or_default();
            check(
                ys.iter().any(|y| *y > row + ui().row),
                "two-dimensional memory layout",
            );
            capture("map", w);
            nav(3, w, cx)
        }
        4 => {
            check(
                samples.iter().any(|(name, _)| *name == "branch"),
                "branching KV cache",
            );
            capture("tree", w);
            check(!s.canvas.reader_open, "reader hidden on initial load");
            let [x, y] = leaf(f, 0);
            click(x, y, w, cx);
            w.on_next_frame(move |w, cx| review(view, 40, Instant::now(), small, w, cx));
            return;
        }
        40 => {
            check(s.canvas.reader_open, "clicking a branch opens the reader");
            click(
                f.x + f.w - ui().small - 2. * ui().control - ui().gap,
                f.y + 2. * ui().band + ui().small + ui().control / 2.,
                w,
                cx,
            );
        }
        5 => {
            check(s.raw, "Raw selected");
            check(
                samples.iter().any(|(k, _)| *k == "monospaced"),
                "raw text is monospaced",
            );
            capture("raw", w);
            if let Some(&last) = samples.iter().rev().find(|(name, _)| *name == "transcript") {
                OBSERVED.with(|v| v.borrow_mut().as_mut().unwrap().push(last));
            }
            w.dispatch_event(
                PlatformInput::Scroll(ScrollEvent {
                    position: point(px(f.x + f.w * 0.75), px(f.y + f.h * 0.55)),
                    delta: gpui::ScrollDelta::Pixels(point(px(0.), px(116.))),
                    ..Default::default()
                }),
                cx,
            );
        }
        6 => {
            let ys: Vec<_> = samples
                .iter()
                .filter(|(name, _)| *name == "transcript")
                .map(|(_, p)| p[1])
                .collect();
            check(
                ys.first()
                    .zip(ys.last())
                    .is_some_and(|(a, b)| (a - b).abs() > 30.)
                    && s.scroll.position() == 0.,
                "independent transcript scroll",
            );
            capture("scrolled", w);
            let height = ui().model_room(f.h) - ui().band;
            let second =
                ui().band + (height - 2. * ui().band) * 1.5 / states::data().sessions.len() as f32;
            click(leaf(f, 1)[0], f.y + 2. * ui().band + second, w, cx);
        }
        7 => {
            check(s.session == 1, "select a different branch");
            capture("branch", w);
            click(f.x + 160., f.y + ui().band + ui().control / 2., w, cx);
        }
        8 | 9 => {
            #[cfg(feature = "snapshots")]
            {
                let pixels = w.render_to_image().expect("expert frame");
                let previous = EXPERT_FRAME.with(|p| p.replace(Some(pixels.as_raw().clone())));
                if let Some(prev) = previous {
                    check(
                        prev.iter()
                            .zip(pixels.as_raw())
                            .filter(|(a, b)| a != b)
                            .count()
                            > 1000,
                        "expert activity changes",
                    );
                }
            }
            if step == 9 {
                capture("routes", w);
                click(right - button / 2., controls_y, w, cx);
            }
        }
        10 => {
            check(
                s.routes.paused && s.routes.next.is_none(),
                "pause cancels the playback deadline",
            );
            PAUSED.with(|v| v.set(s.routes.step));
        }
        11 => {
            check(
                s.routes.step == PAUSED.with(|v| v.get()) && !s.motion.moving(),
                "paused grid stays idle",
            );
            click(right - button * 1.5 - ui().gap, controls_y, w, cx);
        }
        12 => {
            check(
                s.routes.step == PAUSED.with(|v| v.get()) + 1 && s.routes.paused,
                "one token step while paused",
            );
            click(
                right - button * 2. - ui().gap - ui().control,
                controls_y,
                w,
                cx,
            );
        }
        13 => {
            check(
                s.d.reduced && s.routes.next.is_none(),
                "reduced motion suppresses automatic playback",
            );
            click(right - button - ui().control, controls_y, w, cx);
            shortcut("5", w, cx);
        }
        14 => click(f.x + ui().row, inventory_y(f), w, cx),
        15 => {
            #[cfg(feature = "snapshots")]
            {
                let pixels = w.render_to_image().expect("library detail");
                let sample = |n: f32| (n * w.scale_factor()).round() as u32;
                let v = pixels.get_pixel(
                    sample(f.x + f.w / 2.),
                    sample(inventory_y(f) + ui().inventory_row),
                )[1];
                check(v >= 250, "light Library expansion");
            }
            capture("library-open", w);
            edit_active(&view, cx);
        }
        16 => {
            check(s.page == 6, "open the Library settings tab");
        }
        17 => {
            check(
                s.configured.is_some_and(|i| s.library.entries[i].ready()),
                "the editor requires installed files",
            );
            check(
                s.library
                    .installed()
                    .all(|(_, m)| m.state == Presence::Present && m.supported),
                "only complete supported models are editable",
            );
            capture("eligible", w);
            let failed = FAILURES.with(|n| n.get());
            if failed > 0 {
                eprintln!("{failed} review checks failed");
                std::process::exit(1)
            }
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    let next = if step == 40 { 5 } else { step + 1 };
    w.on_next_frame(move |w, cx| review(view, next, Instant::now(), small, w, cx))
}

/// Check the absence of model-specific controls without touching a test directory.
pub(super) fn empty(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    if since.elapsed().as_millis() < 390 {
        w.on_next_frame(move |w, cx| empty(view, step, since, w, cx));
        return;
    }
    let s = view.read(cx);
    assert!(s.active.is_empty() && s.configured.is_none());
    let size = w.viewport_size();
    let f = Frame::new(size.width.as_f32(), size.height.as_f32(), false);
    match step {
        0 => shortcut("5", w, cx),
        1 => {
            assert_eq!(s.page, 4);
            assert!(s.library.installed().next().is_none());
            snapshot("no-models", Frame::narrow(f.width), w);
            shortcut(",", w, cx)
        }
        2 => click(ui().line, settings_y(f, 7), w, cx),
        3 => click(ui().line, settings_y(f, 8), w, cx),
        4 => {
            assert_eq!(s.page, 8);
            println!("Empty model, tool and client settings passed");
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    w.on_next_frame(move |w, cx| empty(view, step + 1, Instant::now(), w, cx))
}

thread_local! {
    /// Construction times and CPU raster counts for distinct Memory sizes only.
    static TIMES: std::cell::RefCell<Vec<(f32,f32,u128,u64)>>=const{std::cell::RefCell::new(Vec::new())};
    /// Carry pixel failures through the rest of this replay.
    static SEAM:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    /// Disabled during regular use.
    static MEASURE:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
}
/// Record construction time only during a resize replay and once per size change.
pub(super) fn measure<T>(f: Frame, build: impl FnOnce() -> T) -> T {
    if !MEASURE.get() {
        return build();
    }
    let count = eremite_gpui::surface::raster_count();
    let start = Instant::now();
    let content = build();
    let elapsed = start.elapsed().as_micros();
    let rasters = eremite_gpui::surface::raster_count() - count;
    TIMES.with_borrow_mut(|samples| {
        if samples.last().is_none_or(|p| p.0 != f.w || p.1 != f.h) {
            samples.push((f.w, f.h, elapsed, rasters))
        }
    });
    content
}
/// Change the size of the test window over the same 24 steps in each build.
pub(super) fn resize(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    // Twelve distinct wider sizes, then twelve steps back to the opening size.
    const STEPS: usize = 24;
    if step == 0 {
        view.update(cx, |s, cx| {
            s.go(1);
            cx.notify()
        });
    } else if step == 1 && since.elapsed().as_millis() < 650 {
        w.on_next_frame(move |w, cx| resize(view, step, since, w, cx));
        return;
    } else {
        MEASURE.set(true);
        let n = TIMES.with_borrow(Vec::len);
        if n == STEPS {
            let mut times = TIMES.with_borrow(Clone::clone);
            times.sort_by_key(|t| t.2);
            let rasters: u64 = times.iter().map(|t| t.3).sum();
            println!(
                "{n} resizes, Memory view construction in us: median {} p95 {} max {}, CPU surface rasters {rasters}",
                times[n / 2].2,
                times[n * 95 / 100].2,
                times[n - 1].2
            );
            if rasters != 0 {
                eprintln!("Resizing rasterized solid memory tiles");
                std::process::exit(1)
            }
            w.remove_window();
            return;
        }
        if since.elapsed().as_secs() > 12 {
            eprintln!("resize timed out after {n} changes");
            std::process::exit(1)
        }
        if step == n + 1 {
            let [width, height] = data().window;
            let shift = if step <= STEPS / 2 {
                step
            } else {
                STEPS - step
            };
            w.resize(size(
                px(width + shift as f32 * 7.),
                px(height + shift as f32 * 4.),
            ));
        } else {
            w.on_next_frame(move |w, cx| resize(view, step, since, w, cx));
            return;
        }
    }
    w.on_next_frame(move |w, cx| resize(view, step + 1, since, w, cx));
}
/// Observe the ring while the pane opens, then inspect the d1 destination.
pub(super) fn polish(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    if since.elapsed().as_millis() < 550 {
        w.on_next_frame(move |w, cx| polish(view, step, since, w, cx));
        return;
    }
    let size = w.viewport_size();
    let f = Frame::new(size.width.as_f32(), size.height.as_f32(), false);
    let samples = OBSERVED.with(|v| v.borrow_mut().replace(Vec::new()).unwrap_or_default());
    match step {
        0 => {
            let [x, y, ..] = Dashboard::new(f.w, f.h).cells[MEMORY];
            click(f.x + x + ui().row, f.y + y + ui().row, w, cx)
        }
        1 => {
            let s = view.read(cx);
            assert_eq!(s.detail, Some(MEMORY));
            let tiles = s.allocations();
            assert_eq!(
                tiles.iter().map(|tile| tile.bytes).sum::<u64>(),
                (s.usage().capacity * (1u64 << 30) as f64) as u64
            );
            assert!(
                tiles
                    .iter()
                    .filter(|tile| tile.model.is_none())
                    .all(|t| t.bytes > 0)
            );
            let x_values: Vec<_> = samples
                .iter()
                .filter(|(k, _)| *k == "circle")
                .map(|(_, p)| p[0])
                .collect();
            assert!(x_values.len() > 2 && (!f.split || x_values.windows(2).any(|p| p[0] != p[1])));
            #[cfg(feature = "snapshots")]
            {
                snapshot("breakdown", f.side < data().sidebar, w);
                let [left, top, width, _] = Frame::new(f.width, f.height, true).drawer;
                let join = left
                    + ui().margin
                    + (width - 2. * ui().margin) * s.usage().shares(s.colors)[0].0;
                let im = w.render_to_image().unwrap();
                let at = |v: f32| (v * w.scale_factor()).round() as u32;
                let high = (at(join - 2.)..=at(join + 3.))
                    .map(|x| im.get_pixel(x, at(top + 157.))[1])
                    .max()
                    .unwrap();
                println!("First allocation join, brightest green channel {high}");
                // The join may contain the lighter series color but never the track.
                SEAM.set(u32::from(high) > (s.colors.middle >> 8 & 255) + 1);
            }
            click(35., nav_y(3), w, cx);
        }
        2 => click(
            f.x + 5. * ui().row + 2. * ui().gap + ui().control + ui().margin + ui().control / 2.,
            f.y + ui().margin,
            w,
            cx,
        ),
        3 => view.update(cx, |_, cx| cx.notify()),
        4 => {
            assert!(samples.iter().any(|(key, _)| *key == "decision"));
            #[cfg(feature = "snapshots")]
            snapshot("decision", f.side < data().sidebar, w);
            println!(
                "Selected {}: chat tree visible {}",
                view.read(cx).model,
                samples.iter().any(|(key, _)| *key == "branch")
            );
            let s = view.read(cx);
            assert_eq!(s.library.entries[s.active[s.model]].kind, "Decision");
            let idx = s.active[s.model];
            let cache = view.update(cx, |v, _| {
                v.configured = Some(idx);
                settings::rows().iter().any(|row| {
                    matches!(
                        row[3].as_str(),
                        "max_cached_states"
                            | "snapshot_prefill"
                            | "snapshot_interval"
                            | "state_tag"
                            | "fp8_kv"
                    ) && v.visible(MODEL_FORM, v.configured, &row[0], &row[3])
                })
            });
            println!("Cache controls visible {cache}");
            if cache || samples.iter().any(|(key, _)| *key == "branch") || SEAM.get() {
                eprintln!("Decision cache tree or progress gap visible");
                std::process::exit(1)
            }
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    w.on_next_frame(move |w, cx| polish(view, step + 1, Instant::now(), w, cx))
}

/// Exercise the real key dispatcher, including the platform copy modifier.
fn shortcut(key: &str, w: &mut Window, cx: &mut App) {
    w.dispatch_event(
        PlatformInput::KeyDown(KeyDownEvent {
            keystroke: Keystroke {
                key: key.into(),
                key_char: None,
                modifiers: gpui::Modifiers {
                    platform: true,
                    ..Default::default()
                },
            },
            is_held: false,
            prefer_character_input: false,
        }),
        cx,
    );
}
/// A point in the terminal run of the first or second session at the fitted scale.
fn leaf(f: Frame, row: usize) -> [f32; 2] {
    let m = ui();
    let width = if row == 0 {
        f.w
    } else {
        Widths::default().split(f.w)
    };
    let plot = width - 2. * m.margin - 2. * m.control - m.small;
    let height = m.model_room(f.h) - 3. * m.band;
    [
        f.x + m.margin + plot * 0.82,
        f.y + 3. * m.band + height * (row as f32 + 0.5) / states::data().sessions.len() as f32,
    ]
}
/// Use the same preview controls and a private, in-memory copy target.
pub(super) fn cache(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    if since.elapsed().as_millis() < 420 {
        w.on_next_frame(move |w, cx| cache(view, step, since, w, cx));
        return;
    }
    let size = w.viewport_size();
    let f = Frame::new(size.width.as_f32(), size.height.as_f32(), false);
    let m = ui();
    let shot = |_name: &str, _win: &Window| {
        #[cfg(feature = "snapshots")]
        snapshot(_name, f.side < data().sidebar, _win);
    };
    let s = view.read(cx);
    let top = f.y + 2. * m.band;
    let height = m.model_room(f.h) - m.band;
    let control = top + m.margin + m.control / 2.;
    let edge = f.x + f.w - m.margin;
    let sep = s.widths.split(f.w);
    let split = f.x + sep;
    let plot = f.w - 2. * m.margin - 2. * m.control - m.small;
    let area = s.widths.text_rect(f.w, height);
    let tx = split + data().space + area[0];
    let ty = top + area[1];
    let fit = edge - (m.row + m.small) / 2.;
    let zoom = edge - m.row - m.small - m.gap - m.control / 2.;
    let canvas_y = top + height / 2.;
    let appearance = |w: &mut Window, cx: &mut App| {
        let [x, y, width, height] = f.footer()[1];
        click(x + width / 2., y + height / 2., w, cx)
    };
    let copy_y = top + height - m.margin - m.control / 2.;
    let drag = |x: f32, y: f32, dx: f32, dy: f32, w: &mut Window, cx: &mut App| {
        mouse(0, x, y, w, cx);
        mouse(1, x + dx, y + dy, w, cx);
        mouse(2, x + dx, y + dy, w, cx);
    };
    let check = |ok: bool, why: &str| {
        if !ok {
            eprintln!("Cache replay step {step} failed: {why}");
            std::process::exit(1)
        }
    };
    match step {
        0 => click(35., nav_y(3), w, cx),
        1 => {
            check(
                s.page == 3 && s.replay_copy.is_some(),
                "disconnected copy target",
            );
            check(!s.canvas.reader_open, "full canvas on entry");
            pinch_at(f.x + m.margin + plot / 2., canvas_y, 0.5, w, cx)
        }
        2 => {
            check(
                (s.canvas.camera.zoom - 1.5).abs() < 0.001
                    && s.canvas
                        .camera
                        .offset
                        .iter()
                        .all(|&a| (a + 0.25).abs() < 0.01),
                "pointer-centered pinch",
            );
            click(fit, control, w, cx);
        }
        30 => {
            check(
                !s.canvas.reader_open && s.canvas.camera == states::Camera::default(),
                "expanded graph at fit",
            );
            shot("canvas", w);
            let branch =
                top + m.band + (height - 2. * m.band) * 1.5 / states::data().sessions.len() as f32;
            click(f.x + m.margin + plot * 0.82, branch, w, cx)
        }
        3 => {
            check(
                s.session == 1 && s.canvas.reader_open,
                "select second branch and open reader",
            );
            shot("side-reader", w);
            escape(w, cx);
        }
        31 => {
            check(
                !s.canvas.reader_open && s.page == 3 && s.session == 1,
                "escape closes only the reader",
            );
            click(zoom, control, w, cx);
        }
        4 => {
            check(s.canvas.camera.zoom == 2., "zoom button");
            drag(f.x + 2. * m.row, canvas_y, m.row, m.line, w, cx);
        }
        5 => {
            check(
                s.canvas.camera.offset.iter().all(|&o| o > -0.5) && s.canvas.drag.is_none(),
                "pan and release",
            );
            shot("zoom", w);
            w.dispatch_event(
                PlatformInput::Scroll(ScrollEvent {
                    position: point(px(f.x + f.w / 2.), px(canvas_y)),
                    delta: gpui::ScrollDelta::Lines(point(0., 1.)),
                    ..Default::default()
                }),
                cx,
            );
        }
        6 => {
            check(
                s.canvas.camera.zoom > 2. && s.scroll.position() == 0.,
                "wheel targets graph",
            );
            click(fit, control, w, cx);
        }
        7 => {
            check(s.canvas.camera == states::Camera::default(), "fit");
            let y =
                top + m.band + (height - 2. * m.band) * 1.5 / states::data().sessions.len() as f32;
            click(f.x + m.margin + plot * 0.82, y, w, cx);
        }
        8 | 13 => {
            check(
                s.canvas.reader_open && s.raw == (step == 13),
                "reader format",
            );
            drag(tx + m.gap, ty + m.line, 3. * m.control, 4. * m.line, w, cx);
        }
        9 | 14 => {
            check(
                s.reader.copy(s.raw, false).is_some_and(|t| t.len() > 40),
                "select visible lines",
            );
            shot(
                if step == 9 {
                    "selection"
                } else {
                    "raw-selection"
                },
                w,
            );
            shortcut("c", w, cx);
        }
        10 | 15 => {
            check(
                s.reader.copy(s.raw, false) == s.replay_copy.as_deref(),
                "exact selection via shortcut",
            );
            shortcut("a", w, cx);
        }
        11 | 16 => {
            check(
                s.reader
                    .copy(s.raw, false)
                    .is_some_and(|t| t.len() > 500 && t.contains("<|im_end|>") == s.raw),
                "select all",
            );
            click(edge - 5. * m.control - 2. * m.gap, copy_y, w, cx);
        }
        12 => {
            check(
                s.reader.copy(false, false) == s.replay_copy.as_deref(),
                "formatted Copy",
            );
            click(edge - 2. * m.control - m.gap, control, w, cx);
        }
        17 => {
            check(
                s.reader.copy(true, false) == s.replay_copy.as_deref(),
                "raw Copy",
            );
            appearance(w, cx);
        }
        18 => {
            check(s.d.dark() && s.d.dark_mix > 0.99, "dark appearance");
            shot("dark-reader", w);
            pinch_at(f.x + m.row * 2., canvas_y, 0.5, w, cx)
        }
        32 => {
            check(
                s.canvas.reader_open && (s.canvas.camera.zoom - 1.5).abs() < 0.001,
                "pinch with sidebar",
            );
            click(edge - m.control / 2., control, w, cx)
        }
        19 => {
            check(
                !s.canvas.reader_open && s.canvas.camera.zoom == 1.5,
                "closing preserves zoom",
            );
            click(fit, control, w, cx)
        }
        20 => {
            check(!s.canvas.reader_open && s.page == 3, "remain in graph");
            shot("dark-canvas", w);
            click(35., nav_y(1), w, cx)
        }
        21 => {
            shot("dark-memory", w);
            click(35., nav_y(0), w, cx)
        }
        22 => {
            shot("dark-overview", w);
            shortcut(",", w, cx)
        }
        23 => {
            shot("dark-settings", w);
            view.update(cx, |s, cx| {
                s.d.reduced = true;
                cx.notify()
            });
            appearance(w, cx)
        }
        24 => {
            check(
                s.page == SETTINGS && !s.d.dark() && s.d.dark_mix == 0. && !s.motion.moving(),
                "reduced motion and idle",
            );
            check(FAILURES.get() == 0, "nested panel gaps");
            println!(
                "Canvas pan, zoom, fit, branch, reader, selection, both copy paths, appearance and reduced motion passed"
            );
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    let next = match step {
        2 => 30,
        30 => 3,
        3 => 31,
        31 => 4,
        18 => 32,
        32 => 19,
        _ => step + 1,
    };
    w.on_next_frame(move |w, cx| cache(view, next, Instant::now(), w, cx))
}

thread_local! {
    /// Build times, raster counts and frame starts for one test interaction.
    static LIBRARY:std::cell::RefCell<Option<Vec<(u128,u64,Instant)>>> = const{std::cell::RefCell::new(None)};
}
/// Measure view construction without including the screenshot or creating a log.
pub(super) fn time_library(build: impl FnOnce() -> (Div, f32)) -> (Div, f32) {
    if LIBRARY.with_borrow(Option::is_none) {
        return build();
    }
    let before = eremite_gpui::surface::raster_count();
    let start = Instant::now();
    let result = build();
    let sample = (
        start.elapsed().as_micros(),
        eremite_gpui::surface::raster_count() - before,
        start,
    );
    LIBRARY.with_borrow_mut(|v| v.as_mut().unwrap().push(sample));
    result
}
/// Collect independent failures so each condition gets tested in one window.
fn verify(ok: bool, name: &str) {
    if !ok {
        eprintln!("FAIL {name}");
        FAILURES.with(|v| v.set(v.get() + 1));
    }
}
/// Report build work and successive frame intervals separately.
fn report_library() {
    let Some(v) = LIBRARY.with_borrow_mut(Option::take) else {
        return;
    };
    let mut times: Vec<_> = v.iter().map(|t| t.0).collect();
    let mut frames: Vec<_> = v
        .windows(2)
        .map(|p| p[1].2.duration_since(p[0].2).as_micros())
        .collect();
    times.sort_unstable();
    frames.sort_unstable();
    let total: u64 = v.iter().map(|t| t.1).sum();
    // A new row may build controls, but changing its height must not rebuild a surface on each frame.
    verify(
        v.len() > 2 && total <= 2,
        "Library builds stable surfaces while its rows move",
    );
    println!(
        "Library frames {}, median build {} us, median interval {} us, redraws {total}",
        v.len(),
        times[times.len() / 2],
        frames.get(frames.len() / 2).copied().unwrap_or_default()
    );
}
/// Exercise the standard macOS gesture dispatch path at a specific anchor.
fn pinch_at(x: f32, y: f32, delta: f32, w: &mut Window, cx: &mut App) {
    let position = point(px(x), px(y));
    w.dispatch_event(
        PlatformInput::MouseMove(MouseMoveEvent {
            position,
            ..Default::default()
        }),
        cx,
    );
    for phase in [
        gpui::TouchPhase::Started,
        gpui::TouchPhase::Moved,
        gpui::TouchPhase::Ended,
    ] {
        w.dispatch_event(
            PlatformInput::Pinch(gpui::PinchEvent {
                position,
                phase,
                delta: if phase == gpui::TouchPhase::Moved {
                    delta
                } else {
                    0.
                },
                ..Default::default()
            }),
            cx,
        );
    }
}
/// Compare the track with the empty gap above it at the same horizontal position.
#[cfg(feature = "snapshots")]
fn scrollbar_visible(f: Frame, w: &Window) -> bool {
    let im = w.render_to_image().expect("model strip");
    let at = |p: f32| (p * w.scale_factor()).round() as u32;
    let x = at(f.x + f.w / 4.);
    let y = f.y + ui().control;
    let color = |dy: f32| im.get_pixel(x, at(y + dy))[1];
    color(ui().gap).abs_diff(color(ui().unit / 2.)) > 3
}

/// Check library expansion, pointer input and the available graph space with many models.
pub(super) fn scale(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    timing: bool,
    w: &mut Window,
    cx: &mut App,
) {
    let s = view.read(cx);
    if since.elapsed().as_secs_f32() < s.d[eremite_gpui::Param::Settle] * 3. / 1000. {
        w.on_next_frame(move |w, cx| scale(view, step, since, timing, w, cx));
        return;
    }
    let size = w.viewport_size();
    let f = Frame::new(size.width.as_f32(), size.height.as_f32(), false);
    let m = ui();
    let top = f.y + 2. * m.band;
    let x = f.x + m.row * 3.;
    let y = top + m.band * 3.;
    let samples = OBSERVED.with_borrow_mut(|v| v.replace(vec![]).unwrap_or_default());
    let last = |name: &str| {
        samples
            .iter()
            .rev()
            .find(|(k, _)| *k == name)
            .map(|(_, p)| *p)
    };
    let shot = |_name: &str, _w: &Window| {
        #[cfg(feature = "snapshots")]
        snapshot(_name, f.side < data().sidebar, _w);
    };
    match step {
        0 => shortcut("5", w, cx),
        1..=4 => {
            report_library();
            LIBRARY.with_borrow_mut(|v| *v = Some(Vec::new()));
            click(f.x + m.row, f.y + m.band + m.margin + m.row / 2., w, cx)
        }
        5 => {
            report_library();
            if timing {
                println!("Focused: {}", w.is_window_active());
                if FAILURES.get() > 0 {
                    std::process::exit(1)
                }
                w.remove_window();
                return;
            }
            click(35., nav_y(3), w, cx)
        }
        6 => {
            let origin = last("tree-origin").unwrap();
            let action = last("tree-action").unwrap();
            let width = if !s.canvas.reader_open {
                f.w
            } else {
                s.widths.split(f.w)
            };
            let button = last("tree-end").unwrap()[0] - action[0];
            verify(
                last("transcript").is_none(),
                "canvas starts without a reader",
            );
            verify(
                (action[1] - origin[1] - (origin[0] + width - action[0] - button)).abs() < 1.,
                "card action has equal top and right insets",
            );
            println!(
                "Initial reader {}, top/right gaps {}/{}",
                last("transcript").is_some(),
                action[1] - origin[1],
                origin[0] + width - action[0] - button
            );
            shot("initial-cache", w);
            pinch_at(x, y, 0.25, w, cx);
        }
        7 => {
            verify(
                (s.canvas.camera.zoom - 1.25).abs() < 0.001,
                "pinch zoom at the default size",
            );
            println!("Initial pinch zoom {}", s.canvas.camera.zoom);
            w.dispatch_event(
                PlatformInput::Scroll(ScrollEvent {
                    position: point(px(x), px(y)),
                    delta: gpui::ScrollDelta::Lines(point(0., 1.)),
                    ..Default::default()
                }),
                cx,
            );
        }
        8 => {
            verify(s.canvas.camera.zoom > 1.25, "wheel zoom after pinch");
            println!("After wheel zoom {}", s.canvas.camera.zoom);
            w.dispatch_event(
                PlatformInput::Scroll(ScrollEvent {
                    position: point(px(x), px(y)),
                    delta: gpui::ScrollDelta::Pixels(point(px(-m.line), px(-m.line))),
                    ..Default::default()
                }),
                cx,
            );
        }
        9 => {
            let span = f.w - 2. * m.margin - 2. * m.control - m.small;
            let zoom = s.canvas.camera.zoom;
            let expected = (1. - zoom) * (x - f.x - m.margin) / span;
            verify(
                (s.canvas.camera.offset[0] - expected + m.line / span).abs() < 0.001
                    && s.scroll.position() == 0.,
                "direct two-finger pan",
            );
            w.dispatch_event(
                PlatformInput::Scroll(ScrollEvent {
                    position: point(px(x), px(y)),
                    modifiers: gpui::Modifiers {
                        platform: true,
                        ..Default::default()
                    },
                    delta: gpui::ScrollDelta::Pixels(point(px(0.), px(-m.row))),
                    ..Default::default()
                }),
                cx,
            );
        }
        10 => {
            verify(
                (s.canvas.camera.zoom - 1.25).abs() < 0.001,
                "Command-scroll zooms out",
            );
            println!("Full canvas zoom {}", s.canvas.camera.zoom);
            view.update(cx, |s, cx| {
                s.tabs.samples = true;
                s.canvas.camera = states::Camera::default();
                cx.notify()
            });
        }
        11 => {
            println!(
                "{} models, first graph {:?}, page overflow {}",
                s.tab_count(),
                last("tree-origin"),
                s.scroll.max
            );
            verify(
                last("tree-origin").is_some_and(|p| (p[1] - top).abs() < 1.) && s.scroll.max == 0.,
                "one model strip keeps graph in view",
            );
            let strip = model_tabs::Rail::new(f.w, s.tab_count(), s.d);
            let [pos, _, width, _] = strip.actions[1];
            click(f.x + pos + width / 2., f.y + m.control / 2., w, cx)
        }
        12 => {
            verify(s.model == 1, "next model");
            let [pos, _, width, _] = model_tabs::Rail::new(f.w, s.tab_count(), s.d).actions[0];
            click(f.x + pos + width / 2., f.y + m.control / 2., w, cx)
        }
        13 => {
            verify(s.model == 0, "previous model");
            shot("many", w);
            #[cfg(feature = "snapshots")]
            verify(
                !scrollbar_visible(f, w),
                "no model scrollbar before scrolling",
            );
            w.dispatch_event(
                PlatformInput::Scroll(ScrollEvent {
                    position: point(px(x), px(f.y + m.control / 2.)),
                    delta: gpui::ScrollDelta::Lines(point(0., -1.)),
                    ..Default::default()
                }),
                cx,
            );
        }
        14 => {
            verify(
                s.tabs.scroll.position() > 0. && s.scroll.position() == 0.,
                "scroll targets the model strip",
            );
            #[cfg(feature = "snapshots")]
            verify(
                scrollbar_visible(f, w),
                "scrolling reveals the model scrollbar",
            );
            // Move the synthetic pointer off both comparison pills and let their hover fade.
            w.dispatch_event(
                PlatformInput::MouseMove(MouseMoveEvent {
                    position: point(px(f.x), px(f.y / 2.)),
                    ..Default::default()
                }),
                cx,
            );
        }
        29 => {
            shot("tab-scroll", w);
            #[cfg(feature = "snapshots")]
            verify(!scrollbar_visible(f, w), "model scrollbar fades at rest");
            #[cfg(feature = "snapshots")]
            {
                // A tab completely outside the track must not leave a bright crescent at its edge.
                let image = w.render_to_image().expect("scrolled tabs");
                let at = |x: f32| (x * w.scale_factor()).round() as u32;
                let y = at(f.y + m.control / 2.);
                let rim = image.get_pixel(at(f.x + 1.), y)[1];
                let bed = image.get_pixel(at(f.x + m.margin), y)[1];
                println!("Outer / inner strip brightness: {rim} / {bed}");
                // The newly exposed leading edge belongs to the next compact pill.
                let pitch = model_tabs::Rail::new(f.w, s.tab_count(), s.d).pitch;
                let next = image.get_pixel(at(f.x + pitch + 1.), y)[1];
                verify(
                    rim.abs_diff(next) <= 2 && rim.abs_diff(bed) <= 2,
                    "offscreen tab clears the inset",
                );
            }
            w.dispatch_event(
                PlatformInput::MouseMove(MouseMoveEvent {
                    position: point(px(f.x + m.control), px(f.y + m.control + m.gap)),
                    ..Default::default()
                }),
                cx,
            );
        }
        32 => {
            #[cfg(feature = "snapshots")]
            verify(scrollbar_visible(f, w), "hover reveals the model scrollbar");
            shot("tab-hover", w);
            let rail = model_tabs::Rail::new(f.w, s.tab_count(), s.d);
            let [left, len] = rail.thumb(s.tabs.scroll.position());
            let y = f.y + m.control + m.gap;
            mouse(0, f.x + left + len / 2., y, w, cx);
            mouse(1, f.x + rail.width, y, w, cx);
        }
        33 => {
            #[cfg(feature = "snapshots")]
            verify(scrollbar_visible(f, w), "captured scrollbar stays visible");
            let rail = model_tabs::Rail::new(f.w, s.tab_count(), s.d);
            mouse(2, f.x + rail.width, f.y + m.control + m.gap, w, cx);
        }
        30 => {
            verify(
                (s.tabs.scroll.position() - s.tabs.scroll.max).abs() < 1.
                    && s.tabs.scroll.drag.is_none(),
                "horizontal thumb released at end",
            );
            let rail = model_tabs::Rail::new(f.w, s.tab_count(), s.d);
            let center = rail.width - (rail.pitch - m.gap) / 2.;
            w.dispatch_event(
                PlatformInput::MouseMove(MouseMoveEvent {
                    position: point(px(f.x + center), px(f.y + m.control / 2.)),
                    ..Default::default()
                }),
                cx,
            );
        }
        31 => {
            verify(
                samples.iter().any(|(k, _)| *k == "model-name"),
                "hover reveals a model name",
            );
            shot("model-hint", w);
            click(f.x + f.w - m.row, f.y + m.control / 2., w, cx)
        }
        15 => {
            verify(
                s.tabs.open && s.tabs.query.read(cx).focus_handle(cx).is_focused(w),
                "picker focus",
            );
            shot("model-picker", w);
            w.dispatch_keystroke(Keystroke::parse("z").unwrap(), cx);
            w.dispatch_keystroke(Keystroke::parse("z").unwrap(), cx);
        }
        16 => {
            shot("model-empty", w);
            verify(
                s.tabs.query.read(cx).edit.text == "zz",
                "type query into focused field",
            );
            shortcut("a", w, cx);
            w.dispatch_keystroke(Keystroke::parse("4").unwrap(), cx);
        }
        17 => {
            shot("model-filtered", w);
            verify(s.tabs.query.read(cx).edit.text == "4", "edit model query");
            w.dispatch_keystroke(Keystroke::parse("8").unwrap(), cx);
        }
        18 => {
            shot("model-found", w);
            w.dispatch_keystroke(Keystroke::parse("enter").unwrap(), cx);
        }
        19 => {
            verify(
                !s.tabs.open && s.model == s.tab_count() - 1,
                "select last result",
            );
            println!(
                "Selected {} scroll {} goal {} max {}",
                s.model,
                s.tabs.scroll.position(),
                s.tabs.scroll.axis.goal,
                s.tabs.scroll.max
            );
            verify(
                (s.tabs.scroll.max - s.tabs.scroll.position()).abs() < 1.,
                "reveal selected model",
            );
            shot("model-last", w);
            click(f.x + f.w - m.row, f.y + m.control / 2., w, cx)
        }
        20 => {
            verify(
                !s.tabs.scroll.axis.moving(),
                "automatic scroll becomes idle",
            );
            verify(s.tabs.open, "reopen picker");
            w.dispatch_keystroke(Keystroke::parse("up").unwrap(), cx);
            w.dispatch_keystroke(Keystroke::parse("enter").unwrap(), cx);
        }
        21 => {
            verify(
                !s.tabs.open && s.model == s.tab_count() - 2,
                "keyboard selection in full list",
            );
            click(f.x + f.w - m.row, f.y + m.control / 2., w, cx)
        }
        22 => escape(w, cx),
        23 => {
            verify(
                !s.tabs.open && s.page == 3 && s.model == s.tab_count() - 2,
                "dismiss picker without navigation",
            );
            w.dispatch_event(
                PlatformInput::Scroll(ScrollEvent {
                    position: point(px(x), px(f.y + m.control / 2.)),
                    delta: gpui::ScrollDelta::Pixels(point(px(m.row), px(0.))),
                    ..Default::default()
                }),
                cx,
            );
            click(m.line, nav_y(0), w, cx)
        }
        24 => {
            verify(
                s.page == 0 && s.tabs.scroll.wake_up().is_none(),
                "leaving Models cancels the hidden scrollbar's fade deadline",
            );
            if FAILURES.get() > 0 {
                std::process::exit(1)
            }
            println!("Passed overflow, wheel, arrows, filter, selection, dismissal and idle");
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    let next = match step {
        14 => 29,
        29 => 32,
        33 => 30,
        30 => 31,
        31 => 15,
        _ => step + 1,
    };
    w.on_next_frame(move |w, cx| scale(view, next, Instant::now(), timing, w, cx))
}

/// Exercise layout changes using the same header and footer hit regions as the user.
pub(super) fn sidebar(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    let s = view.read(cx);
    if since.elapsed().as_secs_f32() < s.d[eremite_gpui::Param::Settle] * 3. / 1000. {
        w.on_next_frame(move |w, cx| sidebar(view, step, since, w, cx));
        return;
    }
    let viewport = w.viewport_size();
    let (width, height) = (viewport.width.as_f32(), viewport.height.as_f32());
    let small = Frame::narrow(width);
    #[cfg(target_os = "macos")]
    if matches!(step, 0 | 2 | 7) {
        let dark = matches!(
            w.appearance(),
            gpui::WindowAppearance::Dark | gpui::WindowAppearance::VibrantDark
        );
        println!(
            "Native frame {:?}, dark page {}",
            w.appearance(),
            s.d.dark()
        );
        // The composited window is outside GPUI. Check each painted edge separately.
        let frame = w.render_to_image().expect("native frame content");
        let (width, height) = frame.dimensions();
        let inset = (ui().unit * w.scale_factor()) as u32;
        for ((x, y), (a, b)) in [
            ((0, height / 2), (inset, height / 2)),
            ((width - 1, height / 2), (width - 1 - inset, height / 2)),
            ((width / 2, 0), (width / 2, inset)),
            ((width / 2, height - 1), (width / 2, height - 1 - inset)),
        ] {
            verify(
                frame.get_pixel(x, y) == frame.get_pixel(a, b),
                "no extra stroke at the window edge",
            );
        }
        verify(
            dark == s.d.dark(),
            "native frame matches the application appearance",
        );
    }
    let folded = s.collapsed.unwrap_or(small);
    let f = Frame::animated(
        width,
        height,
        eremite_gpui::Disclosure { fraction: 0. },
        f32::from(folded),
    );
    let m = ui();
    let observations = OBSERVED.with_borrow_mut(|v| v.replace(vec![]).unwrap_or_default());
    let seen = |name: &str| observations.iter().any(|p| p.0 == name);
    let shot = |_name: &str, _w: &Window| {
        #[cfg(feature = "snapshots")]
        snapshot(_name, small, _w)
    };
    let tap =
        |[x, y, wid, h]: Rect, w: &mut Window, cx: &mut App| click(x + wid / 2., y + h / 2., w, cx);
    let transfer = |w: &mut Window, cx: &mut App| {
        click(f.x + f.w - m.margin - 1.5 * m.row, transfer_y(f), w, cx)
    };
    let current = || s.transfers.values().next();
    match step {
        0 | 5 => tap(f.sidebar_button(), w, cx),
        1 | 6 => {
            let mut trace = observations
                .iter()
                .filter(|p| p.0 == "rail-end")
                .map(|p| p.1[0])
                .collect::<Vec<_>>();
            trace.dedup();
            println!("Sidebar positions {trace:?}");
            verify(
                folded == (if step == 1 { !small } else { small })
                    && trace.len() > 2
                    && trace.last().is_some_and(|&x| (x - f.side).abs() < 1.),
                "sidebar moves and reaches the requested width",
            );
            shot(
                if step == 1 {
                    "rail-toggled"
                } else {
                    "rail-memory"
                },
                w,
            );
            tap(f.footer()[1], w, cx)
        }
        2 => {
            verify(s.d.dark() && s.d.dark_mix > 0.99, "explicit Dark");
            shot("rail-dark", w);
            w.dispatch_event(
                PlatformInput::MouseMove(MouseMoveEvent {
                    position: point(
                        px(f.footer()[2][0] + m.control / 2.),
                        px(f.footer()[2][1] + m.control / 2.),
                    ),
                    ..Default::default()
                }),
                cx,
            );
        }
        3 => {
            verify(seen("service-address"), "endpoint shown on hover");
            shot("service-hint", w);
            w.dispatch_event(
                PlatformInput::MouseMove(MouseMoveEvent {
                    position: point(px(f.x), px(f.y)),
                    ..Default::default()
                }),
                cx,
            );
            click(m.margin + m.small, nav_y(1), w, cx)
        }
        4 => {
            verify(
                s.page == 1 && s.cues.values(("service", 0usize)).0 == 0.,
                "hover clears and Memory opens",
            );
            let tiles = s.allocations();
            let groups = tiles
                .iter()
                .filter(|item| item.model.is_none())
                .collect::<Vec<_>>();
            verify(groups.len() == 3, "separate Server, System and Free groups");
            for (group, (label, amount)) in
                groups.iter().zip(s.usage().legend().into_iter().skip(1))
            {
                verify(
                    group.name == label
                        && group.bytes == group.parts.iter().map(|t| t.bytes).sum::<u64>()
                        && (group.bytes as f64 / (1u64 << 30) as f64 - amount).abs() < 0.00001,
                    "memory agrees with Overview",
                )
            }
            verify(
                seen("reserve-label"),
                "reserve remains legible with the sidebar open",
            );
            shot("rail-grouped", w)
        }
        7 => {
            verify(!s.d.dark() && s.d.dark_mix == 0., "explicit Light");
            shortcut("5", w, cx)
        }
        8 => filter_to(f, 4, w, cx),
        9 => click(f.x + m.row, inventory_y(f), w, cx),
        10 => {
            verify(
                s.selected.is_some() && !seen("transfer-progress") && current().is_none(),
                "idle download has no meter",
            );
            shot("idle-download", w);
            transfer(w, cx)
        }
        11 => {
            verify(
                current().is_some_and(|p| p.active && p.fraction > 0.) && seen("transfer-progress"),
                "download progress appears",
            );
            transfer(w, cx)
        }
        12 => {
            verify(
                current().is_some_and(|p| !p.active && p.fraction > 0.),
                "pause",
            );
            shot("paused-download", w);
            transfer(w, cx)
        }
        13 => {
            verify(current().is_some_and(|p| p.active), "resume");
            view.update(cx, |s, cx| {
                s.d.reduced = true;
                cx.notify()
            });
            tap(f.sidebar_button(), w, cx)
        }
        14 => {
            verify(
                folded != small && !s.motion.moving(),
                "reduced-motion sidebar",
            );
            if FAILURES.get() != 0 {
                std::process::exit(1)
            }
            println!(
                "Sidebar, both appearances, status, grouped totals and transfer actions passed"
            );
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    w.on_next_frame(move |w, cx| sidebar(view, step + 1, Instant::now(), w, cx))
}

/// Inspect the actual shell, card and transfer geometry during navigation.
pub(super) fn layout_check(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    let s = view.read(cx);
    if since.elapsed().as_secs_f32() < s.d[eremite_gpui::Param::Settle] * 3. / 1000. {
        w.on_next_frame(move |w, cx| layout_check(view, step, since, w, cx));
        return;
    }
    let size = w.viewport_size();
    let f = Frame::new(size.width.as_f32(), size.height.as_f32(), false);
    #[cfg(feature = "snapshots")]
    let small = Frame::narrow(f.width);
    let m = ui();
    let samples = OBSERVED.with_borrow_mut(|v| v.replace(vec![]).unwrap_or_default());
    let last = |name: &str| {
        samples
            .iter()
            .rev()
            .find(|(key, _)| *key == name)
            .map(|(_, p)| *p)
            .expect("painted bounds")
    };
    let shot = |_name: &str, _win: &Window| {
        #[cfg(feature = "snapshots")]
        snapshot(_name, small, _win);
    };
    let settings = |w: &mut Window, cx: &mut App| tap_footer(f, 0, w, cx);
    match step {
        0 => {
            println!(
                "Header {} pt, bounce {}, damping {}",
                m.nav_top,
                s.d.bounce,
                s.d.motion().damping
            );
            verify(
                m.nav_top == m.shell + 2. * m.margin && !s.d.bounce && s.d.motion().damping == 1.,
                "balanced header and critically damped controls",
            );
            #[cfg(feature = "snapshots")]
            {
                let image = w.render_to_image().unwrap();
                let at = |v: f32| (v * w.scale_factor()) as u32;
                let sample = |x: f32, y: f32| image.get_pixel(at(x), at(y))[1];
                let header = sample(m.unit, m.small);
                let body = sample(m.unit, f.y + m.row);
                let paper = sample(f.width - m.unit, m.small);
                println!("Header {header}, rail {body}, page {paper}");
                verify(
                    header == body && ((body == paper) == small),
                    "sidebar tint reaches header and clears on collapse",
                );
            }
            shortcut(",", w, cx)
        }
        1 | 2 => {
            let distinct = |name: &str| {
                let mut points = samples
                    .iter()
                    .filter(|(n, _)| *n == name)
                    .map(|(_, p)| *p)
                    .collect::<Vec<_>>();
                points.dedup();
                points.len()
            };
            let rows = distinct("settings-rail");
            let button = distinct("go-settings");
            verify(
                rows >= 3 && button == 1,
                "the settings list moves above a fixed footer button",
            );
            if step == 1 {
                let [top, bottom] = last("settings-card");
                let [start, end] = last("last-setting");
                let right = last("card-end")[0] - last("editor-end")[0];
                println!("Settings gap right {right}, bottom {}", bottom - end);
                verify(
                    (right - (bottom - end)).abs() < 1.,
                    "last field has equal right and bottom margins",
                );
                let above = start - (top + m.group_header + 2. * (m.line + 2. * m.margin));
                println!("Last editor top gap {above}, bottom gap {}", bottom - end);
                verify((above - (bottom - end)).abs() <= 1., "balanced last row");
                #[cfg(feature = "snapshots")]
                {
                    let image = w.render_to_image().unwrap();
                    let at = |v: f32| (v * w.scale_factor()).round() as u32;
                    let stroke = |y: u32| {
                        (at(f.x)..at(f.x + m.control)).find(|x| image.get_pixel(*x, y)[1] < 245)
                    };
                    verify(
                        stroke(at(top) + 1) == stroke(at(bottom) - 2),
                        "settings corners match",
                    );
                }
                shot("server-form", w);
                settings(w, cx)
            } else {
                shortcut("5", w, cx)
            }
        }
        3 => filter_to(f, 4, w, cx),
        4 => click(f.x + m.row, inventory_y(f), w, cx),
        5 => {
            let [a, b] = last("transfer-row");
            let [c, d] = last("transfer-button");
            println!("Action top gap {}, bottom gap {}", c - a, b - d);
            verify(
                ((c - a) - (b - d)).abs() <= 1.,
                "transfer centered between separators",
            );
            if FAILURES.get() != 0 {
                std::process::exit(1)
            }
            println!("Shell, navigation, form and download spacing passed");
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    w.on_next_frame(move |w, cx| layout_check(view, step + 1, Instant::now(), w, cx))
}

/// Send chooser responses to the same controls as the platform callback. No file is opened.
pub(super) fn choices(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    let s = view.read(cx);
    if since.elapsed().as_secs_f32() < s.d[eremite_gpui::Param::Settle] * 2. / 1000. {
        w.on_next_frame(move |w, cx| choices(view, step, since, w, cx));
        return;
    }
    let viewport = w.viewport_size();
    let f = Frame::new(viewport.width.as_f32(), viewport.height.as_f32(), false);
    let m = ui();
    let samples = OBSERVED.with_borrow_mut(|v| v.replace(vec![]).unwrap_or_default());
    let first = |name: &str| {
        let last_x = samples
            .iter()
            .rev()
            .find(|(key, _)| *key == name)
            .expect("picker visible")
            .1[0];
        let top = samples
            .iter()
            .filter(|(key, p)| *key == name && p[0] == last_x)
            .map(|(_, p)| p[1])
            .reduce(f32::min)
            .unwrap();
        [last_x + m.symbol / 2., top + m.line / 2.]
    };
    let shot = |_name: &str, _win: &Window| {
        #[cfg(feature = "snapshots")]
        snapshot(_name, Frame::narrow(f.width), _win);
    };
    let pick = |result, at: [f32; 2], w: &mut Window, cx: &mut App| {
        view.update(cx, |s, _| s.chooser.answer = Some(result));
        click(at[0], at[1], w, cx)
    };
    let [x, y, width, height] = s.tabs.anchor.get();
    let target = (x + width * 0.75, y + height / 2.);
    let file = "sample folder/key.txt";
    let folder = "sample folder/state";
    let key = "server/api_key_file";
    match step {
        0 => shortcut(",", w, cx),
        1 => pick(Ok(Some(PathBuf::from(file))), first("choose-file"), w, cx),
        2 => {
            verify(
                s.forms.get(key, "") == file && s.chooser.asked_for_file == Some(true),
                "file choice updates the form",
            );
            shot("chosen-file", w);
            pick(Ok(None), first("choose-file"), w, cx);
        }
        3 => {
            verify(
                s.forms.get(key, "") == file && s.message.is_none(),
                "cancel preserves input",
            );
            pick(Err(()), first("choose-file"), w, cx);
        }
        4 => {
            verify(
                s.forms.get(key, "") == file && s.message.is_some(),
                "chooser failure preserves input",
            );
            pick(
                Ok(Some(PathBuf::from(folder))),
                first("choose-folder"),
                w,
                cx,
            );
        }
        5 => {
            verify(
                s.forms.get("server/state_dir", "") == folder
                    && s.chooser.asked_for_file == Some(false),
                "folder chooser",
            );
            shot("chosen-folder", w);
            click(m.margin + m.small, settings_y(f, 7), w, cx)
        }
        6 => {
            verify(s.page == 7 && width > 0., "ranking control");
            click(target.0, target.1, w, cx)
        }
        7 => {
            let expected = (0..s.library.entries.len())
                .filter(|&i| s.eligible_decision(i))
                .count();
            verify(
                s.tabs.open && s.result_count() == expected && expected > 0,
                "only enabled decision models",
            );
            shot("ranking-list", w);
            click(
                target.0,
                y + height + m.gap + m.small + s.d.list_row() / 2.,
                w,
                cx,
            )
        }
        8 => {
            verify(
                !s.tabs.open && s.ranking_selection().is_some(),
                "select decision model",
            );
            verify(
                samples.iter().any(|(k, _)| *k == "rank-name"),
                "show the chosen ranking model beside the selector",
            );
            shot("ranking-selected", w);
            click(x + width / 4., target.1, w, cx)
        }
        9 => {
            verify(s.ranking_selection().is_none(), "restore SearXNG");
            view.update(cx, |s, cx| {
                let index = s
                    .active
                    .iter()
                    .copied()
                    .find(|&i| s.library.entries[i].kind == "Decision")
                    .unwrap();
                let mut copy = s.library.entries[index].clone();
                copy.dir = "test-decision".into();
                copy.name = "Sample decision".into();
                s.forms
                    .values
                    .insert("models/test-decision/serve".into(), "on".into());
                s.forms
                    .values
                    .insert("models/test-decision/id".into(), copy.name.clone());
                s.library.entries.push(copy);
                cx.notify()
            });
            click(target.0, target.1, w, cx)
        }
        10 => {
            verify(s.result_count() >= 2, "multiple decision models");
            shot("ranking-multiple", w);
            w.dispatch_keystroke(Keystroke::parse("down").unwrap(), cx);
            w.dispatch_keystroke(Keystroke::parse("enter").unwrap(), cx);
        }
        11 => {
            verify(
                s.forms.get("tools/search_ranking_model", "") == "Sample decision",
                "selected model ID",
            );
            view.update(cx, |s, cx| {
                s.disconnected();
                verify(
                    s.ranking_selection().is_some(),
                    "decision is eligible offline",
                );
                for (_, entry) in s.library.installed().filter(|(_, m)| m.kind == "Decision") {
                    s.forms
                        .values
                        .insert(format!("models/{}/serve", entry.dir), "off".into());
                }
                cx.notify()
            });
            click(target.0, target.1, w, cx)
        }
        12 => {
            verify(
                s.tabs.open && s.result_count() == 0 && s.ranking_selection().is_none(),
                "no eligible models",
            );
            shot("ranking-empty", w);
            escape(w, cx)
        }
        13 => shortcut("5", w, cx),
        14 => {
            let pos = [f.x + f.w - 4.5 * m.row - m.gap, f.y / 2.];
            pick(Ok(Some(PathBuf::from("example-models"))), pos, w, cx)
        }
        15 => {
            verify(
                s.page == 4
                    && s.library.root != std::path::Path::new("example-models")
                    && s.library.folders.contains(&PathBuf::from("example-models"))
                    && !s.chooser.busy,
                "model directory selected",
            );
            shot("folder-library", w);
            if FAILURES.get() > 0 {
                std::process::exit(1)
            }
            println!(
                "File, folder, cancellation, failure, Library selection and all ranking states passed"
            );
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    w.on_next_frame(move |w, cx| choices(view, step + 1, Instant::now(), w, cx))
}

/// Measure the toggle and the last highlighted row in the filtered Library.
pub(super) fn edges(
    view: Entity<Desktop>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    let s = view.read(cx);
    if since.elapsed().as_secs_f32() < 3. * s.d[eremite_gpui::Param::Settle] / 1000. {
        w.on_next_frame(move |w, cx| edges(view, step, since, w, cx));
        return;
    }
    let sz = w.viewport_size();
    let f = Frame::new(sz.width.as_f32(), sz.height.as_f32(), false);
    let m = ui();
    let samples = OBSERVED.with_borrow_mut(|v| v.replace(vec![]).unwrap_or_default());
    let last = |name: &str| {
        samples
            .iter()
            .rev()
            .find(|(k, _)| *k == name)
            .map(|(_, point)| *point)
            .expect("painted control")
    };
    let hover = |x: f32, y: f32, w: &mut Window, cx: &mut App| {
        w.dispatch_event(
            PlatformInput::MouseMove(MouseMoveEvent {
                position: point(px(x), px(y)),
                ..Default::default()
            }),
            cx,
        );
    };
    let shot = |_name: &str, _w: &Window| {
        #[cfg(feature = "snapshots")]
        snapshot(_name, f.compact > 0., _w);
    };
    match step {
        0 => {
            let [x, y, side, _] = f.sidebar_button();
            hover(x + side / 2., y + side / 2., w, cx)
        }
        1 => {
            let [x, y] = last("toggle-edge");
            if f.compact == 0. {
                println!("Toggle left {x}, right inset {}", f.side - x - m.shell)
            } else {
                println!(
                    "Toggle left {x}, reserved controls end at {}",
                    m.margin + 2. * s.d.outer()
                )
            }
            verify(
                (!cfg!(target_os = "macos") || x >= m.margin + 2. * s.d.outer() + m.small)
                    && (2. * y + m.shell - m.nav_top).abs() < 1.,
                "native button clearance",
            );
            verify(
                f.compact > 0. || (f.side - x - m.shell - m.margin).abs() < 1.,
                "trailing alignment",
            );
            let [right, bottom] = last("action-end");
            let [rail_right, _] = last("status-end");
            let [_, foot] = last("settings-end");
            let margins = [
                y,
                f.height - bottom,
                last("page-action")[1] - f.content_bottom(),
                f.y - m.nav_top,
                f.width - right,
                last("go-settings")[0],
                f.side - rail_right,
                f.height - foot,
                last("frame-end")[0] - f.side,
                f.width - last("page-end")[0],
                f.content_bottom() - last("page-end")[1],
            ];
            println!("Outer margins {margins:?}");
            verify(
                margins.iter().all(|p| (*p - m.margin).abs() < 0.5),
                "header, footer, rail and page margins",
            );
            verify(
                [
                    ("go-settings", "settings-end"),
                    ("theme-action", "theme-end"),
                    ("status-dot", "status-end"),
                ]
                .into_iter()
                .zip(f.footer())
                .all(|((start, end), [x, y, w, h])| {
                    last(start) == [x, y] && last(end) == [x + w, y + h]
                }),
                "footer icons have matching sizes and insets",
            );
            shot("toggle-spacing", w);
            shortcut("5", w, cx)
        }
        2 => filter_to(f, 1, w, cx),
        3 => {
            verify(s.filter == 1, "supported models selected");
            view.update(cx, |s, cx| {
                s.inventory.scroll.seek(s.inventory.scroll.max);
                cx.notify()
            })
        }
        4 => {
            let [x, y] = last("hover-end");
            hover(x - m.row, y - m.margin, w, cx)
        }
        5 => {
            let [rx, ry] = last("library-end");
            let [tx, ty] = last("hover-end");
            let [left, _] = last("entry-hover");
            let gaps = [left - f.x, rx - tx, ry - ty];
            println!("Last row margins {gaps:?}");
            verify(
                gaps.iter().all(|g| (*g - m.margin).abs() < 1.),
                "same left, right and lower hover inset",
            );
            shot("library-edges", w);
            edit_active(&view, cx)
        }
        6 => verify(
            s.page == 6 && s.configured.is_some(),
            "Library shows the selected checkpoint settings",
        ),
        7 => {
            shot("model-margins", w);
            click(m.margin + m.small, nav_y(1), w, cx)
        }
        8 => verify(s.page == 1, "Memory opens directly from the editor"),
        9 => {
            shot("server-pool", w);
            verify(
                samples.iter().any(|(tag, _)| *tag == "guard-label"),
                "Guard label visible inside Server",
            );
            let groups = s.allocations();
            verify(
                groups.iter().any(|t| {
                    t.name == "Server"
                        && t.model.is_none()
                        && t.parts.iter().any(|part| {
                            part.kind == eremite_core::view::memory::TileKind::GuardPool
                        })
                }),
                "guard under Server",
            );
            if FAILURES.get() != 0 {
                std::process::exit(1)
            }
            println!("Rail, Library and memory grouping passed");
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    w.on_next_frame(move |w, cx| edges(view, step + 1, Instant::now(), w, cx));
}

/// Check an explicit loopback configuration without installing a menu or using the clipboard.
#[cfg(feature = "snapshots")]
pub(super) fn live_check(view: Entity<Desktop>, w: &mut Window, _cx: &mut App) {
    let start = std::env::args().any(|arg| arg == "--test-start");
    let now = Instant::now();
    w.on_next_frame(move |w, cx| live_step(view, start, 0, now, w, cx))
}
/// Exercise the connected render path through page changes and private process startup.
#[cfg(feature = "snapshots")]
fn live_step(
    view: Entity<Desktop>,
    start: bool,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    use eremite_app::server_run::ServerRun;
    let s = view.read(cx);
    let live = s.live.as_ref().expect("connected test");
    let elapsed = since.elapsed().as_secs_f32();
    if elapsed > 45. || matches!(live.run, ServerRun::Failed { .. }) {
        eprintln!("Connected test failed at {step} ({})", live.label());
        if live.owns_child() {
            view.update(cx, |s, cx| {
                s.stop_armed = true;
                s.power(cx);
                cx.notify()
            });
        }
        std::process::exit(1)
    }
    if step == 0 {
        assert!(live.address().starts_with("127.0.0.1:"));
        if start && s.running {
            panic!("test endpoint already occupied")
        }
    }
    let ready = elapsed > s.d[eremite_gpui::Param::Settle] * 3. / 1000.;
    let mut next = step;
    if ready {
        match step {
            0 if start && live.run == ServerRun::Stopped => {
                view.update(cx, |s, cx| {
                    s.power(cx);
                    cx.notify()
                });
                next = 1
            }
            0 | 1 if s.running && !s.active.is_empty() => {
                assert_eq!(s.active.len(), live.monitor.status.models.len());
                assert!(!start || live.owns_child());
                println!("Connected with {} model(s)", s.active.len());
                snapshot("live-overview", false, w);
                click(ui().line, nav_y(1), w, cx);
                next = 2
            }
            2..=4 if s.page == step - 1 => {
                snapshot(
                    ["live-memory", "live-history", "live-models"][step - 2],
                    false,
                    w,
                );
                if step == 4
                    && !start
                    && live.monitor.status.models[0].kind == eremite_app::feed::Kind::Chat
                {
                    assert!(!live.monitor.status.models[0].status.sessions.is_empty());
                    view.update(cx, |s, cx| {
                        s.canvas.reader_open = true;
                        s.sync_reader(cx);
                        cx.notify()
                    });
                    next = 7;
                } else {
                    if step == 4 {
                        shortcut(",", w, cx)
                    } else {
                        click(ui().line, nav_y(step), w, cx)
                    }
                    next += 1;
                }
            }
            7 if s.session_data.ready => {
                assert!(s.reader.copy(false, true).is_some_and(|s| !s.is_empty()));
                snapshot("live-reader", false, w);
                view.update(cx, |s, cx| {
                    s.close_reader();
                    s.experts = true;
                    cx.notify()
                });
                next = 8
            }
            8 => {
                snapshot("live-experts", false, w);
                view.update(cx, |s, cx| {
                    s.go(SETTINGS);
                    cx.notify()
                });
                next = 5
            }
            5 if s.page == SETTINGS => {
                snapshot("live-settings", false, w);
                if start {
                    assert!(live.owns_child());
                    view.update(cx, |s, cx| {
                        s.stop_armed = true;
                        s.power(cx);
                        cx.notify()
                    });
                }
                next = 6
            }
            6 if !start || (!live.owns_child() && live.run == ServerRun::Stopped) => {
                println!(
                    "Connected dashboard, memory, history, models, settings and shutdown passed"
                );
                w.remove_window();
                return;
            }
            _ => {}
        }
    }
    let since = if next == step { since } else { Instant::now() };
    w.on_next_frame(move |w, cx| live_step(view, start, next, since, w, cx))
}
