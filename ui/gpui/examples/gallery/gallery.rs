//! Individual component samples with local state.
use super::*;
use crate::field::TextField;
use crate::navigation::{Branches, Wheel};
use crate::track::{Kind, Track};
use crate::{
    motion::Spring,
    panel::{self, Design, Panel, Param::*},
    surface::{Finish, Paint},
};
use eremite_gpui::Rect;
use gpui::{Entity, Focusable, SharedString, Toggled};
use panel::{
    Key::{Control, Example},
    Sample::*,
};
use panel::{PERIODS, SECTIONS};

use crate::motion::{Cues, feedback};
use crate::surface::blend;
use gpui::{ScrollEvent, point};
use widgets::{arrow_icon, mark, measured_line};
/// Top tab track.
const NAV: usize = 0;
/// Period selector track.
const SEG: usize = 1;
/// Toggle track.
const SW: usize = 2;
/// Value slider track.
const SL: usize = 3;
/// Position a view inside the sheet.
fn at([x, y, w, h]: Rect) -> gpui::Div {
    place(x, y, w, h)
}
use widgets::{center, text};
/// Slider detents shared by the initial value, keyboard limits and pointer geometry.
const LEVEL_STEPS: f32 = 40.;
/// Each track reserves the same slots for keyboard focus and hover feedback.
const TRACK_START: [usize; 4] = [0, SECTIONS, SECTIONS + PERIODS, SECTIONS + PERIODS + 1];

/// A local change to the component sheet.
#[derive(Clone, Copy)]
enum Action {
    /// Apply a message editor action.
    Composer(composer::Command),
    /// Toggle the latched button.
    Pin,
    /// Open or close a card.
    Card(usize),
    /// Show or hide the cascading menu.
    Browse,
    /// Clear the sample checkbox.
    Close,
    /// Set the checkbox state.
    Check(bool),
    /// Choose the color or size picker.
    Menu(bool),
    /// Show the inspector.
    Reveal,
    /// Select a swatch.
    Color(usize),
    /// Choose a row in the scrolling list.
    Row(usize),
    /// Choose a size.
    Choice(usize),
    /// Expand the sample tree.
    Expand,
    /// Start or pause simulated progress.
    Play,
    /// Clear the search field.
    Clear,
    /// Set progress from a percentage.
    SetProgress(usize),
}
/// Window state for the local component examples.
struct Gallery {
    /// Test options parsed once at launch.
    flags: Flags,
    /// Embedded labels and values.
    defs: &'static panel::Config,
    /// Stable color choices. Only the leading accent follows theme transitions.
    tones: Vec<(String, Option<u32>)>,
    /// Size choices shared by the trigger and its popup.
    sizes: Vec<(String, Option<u32>)>,
    /// Inspector entity.
    panel: Entity<Panel>,
    /// Current dimensions and appearance.
    d: Design,
    /// Layout and simulation settings local to the example.
    layout: panel::Layout,
    /// Reusable cache for this window.
    paint: Paint,
    /// Message bar state.
    composer: composer::Composer,
    /// Sheet origin along the horizontal axis.
    left: f32,
    /// Previous render time.
    last: Instant,
    /// Last render cost in microseconds.
    draw_us: f64,
    /// Progress of the expandable detail row.
    transitions: eremite_gpui::Transitions,

    /// Position of the list selection.
    highlight: Spring,
    /// Whether the picker contains swatches.
    color_menu: bool,
    /// Sidebar selection track.
    sidebar: Track,
    /// Keyboard focus for the window.
    focus: FocusHandle,
    /// Keyboard destinations for focusable tracks.
    handles: [FocusHandle; TRACK_START[SL] + 1],
    /// Text, search and numeric fields.
    inputs: [Entity<TextField>; 3],
    /// Tabs, period selector, switch and slider.
    tracks: [Track; 4],
    /// Navigation and intent for the cascading menu.
    tree: Branches,
    /// Vertical scrolling of the row sample.
    list: Wheel,
    /// Scroll positions of the whole sheet.
    pan: [Wheel; 2],
    /// Next pending redraw deadline.
    timer: Option<Instant>,
    /// Open states of the sample cards.
    cards: [bool; 2],
    /// Animated height fractions of the cards.
    folds: [eremite_gpui::Disclosure; 2],
    /// Shared hover and press signals.
    cues: Cues,
    /// Inspector emphasis on affected headings.
    hints: [Spring; SECTIONS],
    /// Progress toward the dark appearance.
    night: Spring,

    /// Progress toward rounded rectangles.
    shape: Spring,
    /// Picker visibility.
    fade: Spring,
    /// Visible fraction of the inspector.
    enter: Spring,
    /// Animated checkbox fill.
    check_anim: Spring,
    /// Current pin rotation and depth.
    pin: Spring,
    /// Whether the control is latched.
    pinned: bool,
    /// Animated picker highlight.
    menu_hover: Spring,
    /// Row under the pointer.
    menu_active: Option<usize>,
    /// Focus emphasis on each input.
    field_focus: [Spring; 3],
    /// Whether the simulated task is advancing.
    running: bool,
    /// Sheet origin along the vertical axis.
    offset: f32,

    /// Displayed fraction completed.
    bar_progress: Spring,
    /// Resolved proportional font.
    ui: SharedString,
    /// Resolved monospace font.
    mono: SharedString,
    /// Checkbox selection.
    check: bool,
    /// Selected size index.
    choice: usize,
    /// Whether a picker accepts input.
    open: bool,
    /// Selected list index.
    row: usize,
    /// Whether the secondary detail is visible.
    expanded: bool,
    /// Target fraction completed.
    progress: f32,
    /// Fraction of list width allocated to names.
    divider: f32,
    /// Starting position of a divider drag.
    split: Option<f32>,
}

/// One set of bounds drives painting, hit regions, keyboard movement and scrolling.
#[derive(Clone, Copy)]
struct Plan {
    /// Current composer height in control units.
    composer_height: f32,
    /// Left column origin.
    a: f32,
    /// Middle column origin.
    b: f32,
    /// Right column origin.
    c: f32,
    /// Width of a sample column.
    col: f32,
    /// Sidebar width.
    side_width: f32,
    /// Vertical distance between controls.
    step: f32,
    /// Top heading position.
    first: f32,
    /// Second heading position.
    second: f32,
    /// List heading position.
    third: f32,
    /// Last heading position.
    bottom: f32,
    /// Top of the control samples.
    controls: f32,
    /// Top of the button samples.
    buttons: f32,
    /// Top of the lists and cards.
    details: f32,
    /// Top of the progress and chart samples.
    meters: f32,
    /// Vertical distance between sidebar rows.
    pitch: f32,
    /// Sidebar height.
    side_height: f32,
    /// Tab strip bounds.
    nav: Rect,
    /// Sheet width.
    width: f32,
    /// Sheet height.
    height: f32,
    /// Available list height.
    list_h: f32,
}
impl Plan {
    /// Construct the initial state from the supplied metrics.
    fn new(d: Design, layout: panel::Layout) -> Self {
        let u = &panel::config().studio;
        let margin = u.margin_sheet;
        let gutter = u.column_gap;
        let col = layout[Width]
            .max(d[Font] * 19. + d.gap() * 2.)
            .max(3. * d.outer() + d.gap() * 2.);
        let side_width = u.sidebar_width.max(d[Font] * 21. + d.gap() * 3.);
        let width = (2. * (col + margin + gutter) + side_width).max(u.preview);
        let spare = (width - side_width - 2. * (col + gutter)) / 2.;
        let a = spare;
        let b = a + col + gutter;
        let c = b + col + gutter;
        let gap = u.section_gap.max(d.row() + d.inset());
        let step = d.outer() + d.gap() * 2.;
        let first = 2. * margin + d.inset();
        let controls = first + gap;
        let second = controls + step * 2. + d.outer() + gap;
        let buttons = second + gap;
        let third = buttons + step + d.outer() + gap;
        let details = third + gap;
        let list_h = d.list_row() * 6. + 2. * d.inset();
        let pitch = d.outer() * layout[SidePitch];
        let side_height = sidebar::ITEMS.len() as f32 * pitch + 2. * d.pad();
        let bottom = (details + list_h).max(controls + side_height) + gap;
        let meters = bottom + gap;
        let height = meters
            + step
            + d.outer()
            + d.row()
            + composer::extent(d, layout[ComposerHeight])
            + margin;
        let length = u
            .tab_width
            .max(SECTIONS as f32 * d[Font] * 5.5)
            .min(width - 2. * d.inset());
        let nav = [
            (width - length) / 2.,
            (first - d.outer()) / 2.,
            length,
            d.outer(),
        ];
        Self {
            a,
            b,
            c,
            col,
            side_width,
            composer_height: layout[ComposerHeight],
            step,
            first,
            second,
            third,
            bottom,
            controls,
            buttons,
            details,
            meters,
            pitch,
            side_height,
            nav,
            width,
            height,
            list_h,
        }
    }
    /// Center a sidebar destination at the current pitch.
    fn side_center(self, i: usize) -> f32 {
        self.controls
            + self.side_height / 2.
            + (i as f32 - (sidebar::ITEMS.len() - 1) as f32 / 2.) * self.pitch
    }
    /// Find the period selector bounds.
    fn segment(self, d: Design) -> Rect {
        [self.a, self.controls, self.col, d.outer()]
    }
    /// Use the same strip for drag positions, hit regions and displayed segments.
    fn strip(self, d: Design, channel: usize) -> widgets::Strip {
        let nav = channel == NAV;
        let rect = if nav { self.nav } else { self.segment(d) };
        widgets::Strip::new(rect, d, panel::config().labels(nav).len())
    }
    /// Calculate the first handle position and step.
    fn track(self, d: Design, k: usize) -> (f32, f32) {
        let c = d.content();
        if k == NAV || k == SEG {
            let strip = self.strip(d, k);
            (strip.start, strip.step)
        } else if k == SW {
            panel::switch_track(d, self.a)
        } else {
            let pad = d[Icon] + d.gap() + c * d[ThumbW] / 2.;
            (self.a + pad, (self.col - 2. * pad) / LEVEL_STEPS)
        }
    }
    /// Scroll destination for a tab.
    fn target(self, i: usize) -> (f32, f32) {
        match i {
            0 => (self.a, self.first),
            1 => (self.a, self.second),
            2 => (self.b, self.first),
            3 => (self.b, self.third),
            4 => (self.a, self.third),
            5 => (self.a, self.bottom),
            6 => (self.b, self.bottom),
            _ => (self.c, self.first),
        }
    }
}
/// Update motion and report whether it needs another frame.
fn tick(d: Design, s: &mut Spring, n: f32, dt: f32) -> bool {
    d.response(s, n, dt);
    s.moving()
}

impl Gallery {
    /// Construct the initial state from the supplied metrics.
    fn new(design: Design, flags: Flags, win: &mut Window, cx: &mut Context<Self>) -> Self {
        let panel = cx.new(|cx| Panel::new(design, cx));
        let layout = panel.read(cx).current.layout;
        let defs = panel::config();
        let default = eremite_gpui::Theme::default();
        let custom = design.theme.light.accent != default.light.accent
            || design.theme.dark.accent != default.dark.accent;
        let mut tones: Vec<_> = defs
            .swatches
            .iter()
            .map(|sw| (sw.name.clone(), sw.color))
            .collect();
        let first = tones.first_mut().expect("theme accent");
        if custom {
            first.0 = "Theme".to_owned();
        }
        first.1 = Some(design.accent());
        let sizes = defs
            .sizes
            .iter()
            .cloned()
            .map(|name| (name, None))
            .collect();
        let available = win.text_system().all_font_names();
        let choose = |names: &[String], fallback: SharedString| {
            names
                .iter()
                .find(|n| available.contains(n))
                .cloned()
                .map(SharedString::from)
                .unwrap_or(fallback)
        };
        let ui = choose(&defs.studio.ui, win.text_style().font().family);
        let mono = choose(&defs.studio.mono, ui.clone());
        cx.observe(&panel, |_, _, cx| cx.notify()).detach();
        let focus = cx.focus_handle();
        win.focus(&focus, cx);
        let inputs = [("Cedar", "Name"), ("", "Search"), ("12", "Size")].map(|(value, title)| {
            let field = cx.new(|cx| TextField::new(value, title, cx));
            cx.observe(&field, |_, _, cx| cx.notify()).detach();
            field
        });
        cx.observe_window_activation(win, |g, w, cx| {
            if !w.is_window_active() {
                g.lost_focus(cx)
            }
        })
        .detach();
        let now = Instant::now();
        Self {
            flags,
            defs,
            tones,
            sizes,
            panel,
            d: design,
            layout,
            paint: Paint::default(),
            composer: composer::make(cx),
            left: 0.,
            last: now,
            draw_us: 0.,
            transitions: Default::default(),

            highlight: Spring::at(2.),
            color_menu: false,
            sidebar: Track::new(
                Kind::Tab,
                0.,
                (sidebar::ITEMS.len() - 1) as f32,
                0.,
                1.,
                now,
            ),
            focus,
            handles: std::array::from_fn(|_| cx.focus_handle()),
            inputs,
            tracks: [
                Track::new(Kind::Tab, 0., (SECTIONS - 1) as f32, 0., 1., now),
                Track::new(Kind::Tab, 1., (PERIODS - 1) as f32, 0., 1., now),
                Track::new(Kind::Switch, 1., 1., 0., 1., now),
                Track::new(Kind::Slider, LEVEL_STEPS / 2., LEVEL_STEPS, 0., 1., now),
            ],
            tree: Branches::new(defs.studio.groups.iter().map(Vec::len)),
            list: Wheel::default(),
            pan: Default::default(),
            timer: None,
            cards: [true, false],
            folds: [eremite_gpui::Disclosure { fraction: 0. }; 2],
            cues: Cues::default(),
            hints: [Spring::default(); SECTIONS],
            night: Spring::at(design.dark_mix),

            shape: Spring::at(design.shape_mix),
            fade: Default::default(),
            enter: Spring::at(1.),
            check_anim: Spring::default(),
            pin: Spring::at(1.),
            pinned: true,
            menu_hover: Spring::default(),
            menu_active: None,
            field_focus: [Spring::default(); 3],
            running: false,
            offset: 0.,

            bar_progress: Spring::at(0.42),
            ui,
            mono,
            check: false,
            choice: 1,
            open: false,
            row: 2,
            expanded: true,
            progress: 0.42,
            divider: 0.5,
            split: None,
        }
    }
    /// Cancel pending gestures and restore temporary values.
    fn lost_focus(&mut self, cx: &mut Context<Self>) {
        self.cancel();
        self.cues.clear();
        self.panel.update(cx, |p, cx| p.abort(cx));
        cx.notify()
    }
    /// End active drags and dismiss menus.
    fn cancel(&mut self) {
        for a in &mut self.tracks {
            if a.down() {
                a.cancel()
            }
        }
        if let Some(x) = self.split.take() {
            self.divider = x
        }
        self.open = false;
        self.tree.close();
        self.composer.close();
        self.sidebar.cancel();
        self.list.cancel();
        self.menu_active = None;
    }
    /// Scroll to the selected group on a smaller viewport.
    fn finish_tab(&mut self) {
        let index = self.tracks[NAV].selected as usize;
        let layout = Plan::new(self.d, self.layout);
        let (x, y) = layout.target(index);
        if layout.height > panel::config().studio.height {
            self.pan[1].seek((y - layout.first).max(0.))
        }
        if layout.width > panel::config().studio.preview {
            self.pan[0].seek((x - layout.a).max(0.))
        }
    }
    /// Forward a pointer change to the captured control.
    fn drag(&mut self, x: f32, y: f32, released: bool, cx: &mut Context<Self>) {
        if let Some(delta) = self.list.drag {
            let l = Plan::new(self.d, self.layout);
            let (top, travel, _) = self.thumb(l);
            self.list.seek(
                ((y - self.offset - top - delta) / travel.max(1.)).clamp(0., 1.) * self.list.max,
            );
            if released {
                self.list.drag = None;
            }
            cx.notify();
            return;
        }
        if self.panel.read(cx).captured() {
            self.panel.update(cx, |p, cx| p.moved(x, y, released, cx));
            return;
        }
        let now = Instant::now();
        let x = x - self.left;
        if self.sidebar.down() {
            if released {
                self.sidebar.end(y - self.offset, now)
            } else {
                self.sidebar.drag(y - self.offset, now)
            }
            cx.notify();
        }
        let end_nav = self.tracks[NAV].down() && released;
        for a in &mut self.tracks {
            if a.down() {
                if released {
                    a.end(x, now)
                } else {
                    a.drag(x, now)
                }
                cx.notify()
            }
        }
        if end_nav {
            self.finish_tab()
        }
        if self.split.is_some() {
            let layout = Plan::new(self.d, self.layout);
            self.divider = ((x - layout.b) / layout.col).clamp(0.38, 0.58);
            if released {
                self.split = None
            }
            cx.notify()
        }
    }
    /// Add pointer and keyboard events to a track.
    fn handle(
        &self,
        base: gpui::Div,
        channel: usize,
        n: usize,
        name: impl Into<SharedString>,
        cx: &Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        let index = TRACK_START[channel] + n;
        let focus = self.handles[index].clone();
        let id = ("track", index);

        let hit = base
            .id(id)
            .track_focus(&focus)
            .aria_label(name)
            .tab_stop(true)
            .cursor_pointer()
            .focus_visible(|s| s.border_1().border_color(rgb(self.d.focus_ink())))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |g, e: &MouseDownEvent, w, cx| {
                    w.focus(&focus, cx);
                    g.cancel();
                    g.tracks[channel].begin(e.position.x.as_f32() - g.left, Instant::now());
                    cx.notify()
                }),
            )
            .on_key_down(cx.listener(move |g, e: &KeyDownEvent, _, cx| {
                let a = &mut g.tracks[channel];
                let step = if channel == SL && e.keystroke.modifiers.shift {
                    5.
                } else {
                    1.
                };
                let target = match e.keystroke.key.as_str() {
                    "left" | "down" => a.selected - step,
                    "right" | "up" => a.selected + step,
                    "home" => 0.,
                    "end" => a.end,
                    "space" | "enter" if channel == SW => 1. - a.selected,
                    "space" | "enter" if channel == NAV || channel == SEG => n as f32,
                    _ => return,
                };
                a.update(Instant::now());
                a.choose(target);
                if channel == NAV {
                    g.finish_tab()
                }
                cx.stop_propagation();
                cx.notify()
            }));
        let hit = feedback(hit, id, |g| &mut g.cues, cx);
        let a = &self.tracks[channel];
        match a.kind {
            Kind::Tab => hit.role(Role::Tab).aria_selected(a.selected as usize == n),
            Kind::Switch => hit.role(Role::Switch).aria_toggled(if a.selected == 1. {
                Toggled::True
            } else {
                Toggled::False
            }),
            Kind::Slider => hit
                .role(Role::Slider)
                .aria_min_numeric_value(0.)
                .aria_max_numeric_value(a.end.into())
                .aria_numeric_value(a.position.goal.into())
                .aria_numeric_value_step(1.),
        }
    }
    /// Apply an action to the local examples.
    fn act(&mut self, action: Action, cx: &mut Context<Self>) {
        let open = self.open;
        self.open = false;
        if !matches!(action, Action::Composer(_)) {
            self.composer.close()
        }
        match action {
            Action::Composer(cmd) => {
                self.tree.close();
                self.composer.perform(cmd);
            }
            Action::Card(i) => {
                self.cards[i] = !self.cards[i];
            }
            Action::Browse => {
                if self.tree.open {
                    self.tree.close()
                } else {
                    self.tree.show()
                }
            }
            Action::Pin => self.pinned = !self.pinned,
            Action::Close => self.check = false,
            Action::Check(v) => self.check = v,
            Action::Menu(color) => {
                if self.color_menu != color {
                    self.fade = Default::default()
                }
                self.open = !open || self.color_menu != color;
                self.color_menu = color;
                self.menu_active = None;
                self.menu_hover = Spring::at(self.selection(color, cx) as f32);
            }
            Action::Reveal => self.panel.update(cx, |p, cx| p.hide(cx)),
            Action::Color(i) => self.panel.update(cx, |p, cx| p.choose_color(i, cx)),
            Action::Choice(i) => self.choice = i,
            Action::Row(i) => self.row = i,
            Action::Expand => self.expanded = !self.expanded,
            Action::Clear => self.inputs[1].update(cx, |f, cx| f.set("", cx)),
            Action::Play => {
                if self.progress >= 1. {
                    self.progress = 0.;
                }
                if self.d.reduced {
                    // One simulated second per click without an animation loop.
                    self.progress = (self.progress + 1. / self.layout[Period]).min(1.);
                } else {
                    self.running = !self.running;
                }
            }
            Action::SetProgress(v) => {
                self.running = false;
                self.progress = v as f32 / 100.;
            }
        }
        cx.notify()
    }
    /// Bind a control to its label and callback.
    fn hit(
        &self,
        v: gpui::Div,
        key: impl Into<gpui::ElementId>,
        title: impl Into<SharedString>,
        action: Action,
        cx: &Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        widgets::action(
            self.d,
            v,
            key,
            title,
            |g| &mut g.cues,
            move |g, cx| g.act(action, cx),
            cx,
        )
    }
    /// Render a tab strip at the supplied location.
    fn strip(&self, l: Plan, channel: usize, cx: &Context<Self>) -> gpui::Div {
        let names = self.defs.labels(channel == NAV);
        let spec = l.strip(self.d, channel);
        let mut strip = spec.paint(&self.paint, &self.tracks[channel], names, 1., true, |i| {
            self.cues.values(("track", TRACK_START[channel] + i)).0
        });
        for (i, t) in names.iter().enumerate() {
            strip = strip.child(self.handle(at(spec.cell(i)), channel, i, t.clone(), cx))
        }
        strip
    }
    /// Show adjustable tracks, checkbox and pin.
    fn controls(&self, l: Plan, cx: &Context<Self>) -> gpui::Div {
        let d = self.d;
        let inset = d.inset();
        let icon = d[Icon];
        let h = d.outer();
        let y = l.controls + l.step + h / 2.;
        let sw_y = y + l.step;
        let start = l.a;
        let mut group = self.strip(l, SEG, cx);
        let sw = d.switch_width();

        let a = l.a + icon + d.gap();
        let b = l.a + l.col - icon - d.gap();
        let radius = d[Rail] / 2.;
        group = group
            .child(widgets::switch(
                &self.paint,
                &self.tracks[SW],
                sw_y,
                self.cues.values(("track", TRACK_START[SW])).0,
            ))
            .child(widgets::slider(
                &self.paint,
                &self.tracks[SL],
                y,
                self.cues.values(("track", TRACK_START[SL])).0,
            ));
        let track = &self.tracks[SL];
        for i in 0..2 {
            let pos = if i == 0 { l.a } else { l.a + l.col - icon };
            let delta = icon / 4.;
            let mut glyph = place(pos, y - icon / 2., icon, icon);
            let col = d.muted();
            for k in 0..2 {
                let v = k as f32 * delta;
                glyph = glyph.child(
                    place(v, v, icon - delta, icon - delta * 1.5)
                        .border_1()
                        .border_color(rgb(col))
                        .rounded(px(delta))
                        .when(k == 1, |p| p.bg(rgb(if i == 1 { col } else { d.paper() }))),
                );
            }
            let end = track.start + track.step * track.end * i as f32;
            group = group.child(glyph).child(
                place(end - inset / 4., y + radius + inset, inset / 2., inset / 2.)
                    .rounded_full()
                    .bg(rgb(d.muted()))
                    .opacity(0.5),
            )
        }
        let tick = self.check_anim.value.clamp(0., 1.);
        let size = icon + inset / 2.;
        let cb = l.a + l.col / 2. - icon * 2.;
        let check = widgets::checkbox(
            &self.paint,
            d,
            [cb, sw_y - size / 2., size, size],
            tick,
            self.cues.feel("check"),
        );
        let check_label = text(
            [cb + size + d.inset(), sw_y - h / 2., d[Font] * 4.8, h],
            "Selected",
        );
        let hit = self
            .hit(
                place(cb, sw_y - h / 2., size + d[Font] * 4.8, h),
                "check",
                "Selected",
                Action::Check(!self.check),
                cx,
            )
            .role(Role::CheckBox)
            .aria_toggled(if self.check {
                Toggled::True
            } else {
                Toggled::False
            });
        let pin_w = (d[Font] * 5. + d.pad()).min(l.col * 0.32);
        let px0 = l.a + l.col - pin_w;
        let p = self.pin.value.clamp(0., 1.);
        let bg = widgets::pin(
            &self.paint,
            d,
            [px0, sw_y - h / 2., pin_w, h],
            "Pin",
            p,
            self.cues.feel("pinned"),
        );
        group
            .child(self.handle(
                place(start - inset, sw_y - h / 2., sw + 2. * inset, h),
                SW,
                0,
                "Switch",
                cx,
            ))
            .child(self.handle(
                place(a - inset, y - h / 2., b - a + 2. * inset, h),
                SL,
                0,
                "Level",
                cx,
            ))
            .child(check)
            .child(check_label)
            .child(hit)
            .child(
                self.hit(bg, "pinned", "Pin", Action::Pin, cx)
                    .aria_selected(self.pinned),
            )
    }
    /// Bind a text action to a gallery command.
    fn plain(
        &self,
        rect: Rect,
        name: &'static str,
        id: &'static str,
        action: Action,
        cx: &Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        self.hit(
            widgets::text_action(rect, name, self.d, self.cues.values(id)),
            id,
            name,
            action,
            cx,
        )
    }
    /// Build the button examples.
    fn buttons(&self, l: Plan, cx: &Context<Self>) -> gpui::Div {
        let d = self.d;
        let h = d.outer();
        let gap = d.gap();
        let bw = (l.col - 2. * gap) / 3.;
        let mut group = place(0., 0., l.width, l.height);
        for (i, name) in ["Confirm", "Cancel", "Disabled"].into_iter().enumerate() {
            let origin = [l.a + (bw + gap) * i as f32, l.buttons];
            let key = ("action", i);
            let variant = if i == 0 {
                widgets::ButtonVariant::Primary
            } else {
                widgets::ButtonVariant::Standard
            };
            let face = widgets::Button::new(name).variant(variant).paint(
                &self.paint,
                d,
                origin,
                bw,
                self.cues.feel(key),
            );
            group = if i == 2 {
                group.child(face.opacity(0.42))
            } else {
                group.child(self.hit(face, key, name, Action::Check(i == 0), cx))
            };
        }
        let y = l.buttons + l.step;
        let side = d.row() + d.inset();
        let close = widgets::close(
            &self.paint,
            [l.a + l.col - side, y + (h - side) / 2., side, side],
            d,
            self.cues.feel("sample-close"),
        );
        group
            .child(self.plain(
                [l.a, y, bw, h],
                "Reset",
                "sample-reset",
                Action::Check(false),
                cx,
            ))
            .child(self.plain(
                [l.a + bw + gap, y, bw, h],
                "Select",
                "sample-select",
                Action::Check(true),
                cx,
            ))
            .child(self.hit(close, "sample-close", "Close selection", Action::Close, cx))
    }
    /// Build the three text editing examples.
    fn fields(&self, l: Plan, cx: &mut Context<Self>) -> gpui::Div {
        let d = self.d;
        let mut group = widgets::group();
        for (i, f) in self.inputs.iter().enumerate() {
            let v = &f.read(cx).edit.text;
            let valid = i != 2 || (1..=96).contains(&v.parse::<u32>().unwrap_or(0));
            let icon = d[Icon];
            let prefix = match i {
                1 => Some(
                    div()
                        .relative()
                        .size(px(icon))
                        .child(
                            place(0., 0., icon * 0.7, icon * 0.7)
                                .rounded_full()
                                .border_1()
                                .border_color(rgb(d.muted())),
                        )
                        .child(mark(
                            icon / 2.,
                            icon / 2.,
                            icon,
                            0.,
                            d.muted(),
                            &[[0.1, 0.1, 0.38, 0.38]],
                        ))
                        .into_any_element(),
                ),
                2 => Some(
                    div()
                        .text_color(rgb(d.muted()))
                        .child("Size")
                        .into_any_element(),
                ),
                _ => None,
            };
            let suffix = match i {
                1 if !v.is_empty() => Some(
                    self.hit(
                        div().relative().size(px(icon)).child(widgets::close(
                            &self.paint,
                            [0., 0., icon, icon],
                            d,
                            self.cues.values("clear"),
                        )),
                        "clear",
                        "Clear",
                        Action::Clear,
                        cx,
                    )
                    .into_any_element(),
                ),
                2 => Some(
                    div()
                        .text_color(rgb(if valid { d.muted() } else { 0x555555 }))
                        .child(if valid { "pt" } else { "Enter 1 to 96" })
                        .into_any_element(),
                ),
                _ => None,
            };
            group = group.child(
                widgets::Input {
                    field: f.clone(),
                    prefix,
                    suffix,
                    valid,
                    focus: self.field_focus[i].value,
                }
                .paint(
                    &self.paint,
                    d,
                    [l.b, l.controls + l.step * i as f32, l.col, d.outer()],
                    cx,
                ),
            );
        }
        group
    }
    /// The inspector owns the accent. The size only belongs to the demonstration.
    fn selection(&self, color: bool, cx: &App) -> usize {
        if color {
            self.panel.read(cx).current.color
        } else {
            self.choice
        }
    }
    /// Share choices, selection and layout between a trigger and its floating list.
    fn picker(&self, l: Plan, color: bool, cx: &App) -> eremite_gpui::menu::Picker<'_> {
        let d = self.d;
        let visible = self.color_menu == color;
        eremite_gpui::menu::Picker {
            id: if color { "tones" } else { "sizes" },
            items: if color { &self.tones } else { &self.sizes },
            trigger: [
                l.b,
                l.buttons + if color { 0. } else { l.step },
                l.col,
                d.outer(),
            ],
            width: (d[Font] * 7.
                + d[Icon] * if color { 2. } else { 1. }
                + 4. * d.pad()
                + 2. * d.inset())
            .min(l.col),
            selected: self.selection(color, cx),
            open: self.open && visible,
            opacity: if visible { self.fade.value } else { 0. },
            highlight: self.menu_hover.value,
            paint: &self.paint,
            design: d,
        }
    }
    /// Draw the color and size selectors.
    fn pickers(&self, l: Plan, cx: &Context<Self>) -> gpui::Div {
        let mut root = widgets::group();
        for (i, name) in ["Tone", "Size"].into_iter().enumerate() {
            let color = i == 0;
            let picker = self.picker(l, color, cx);
            let id = ("picker", i);
            root = root.child(
                self.hit(
                    picker.button(name, self.cues.feel(id)),
                    id,
                    name,
                    Action::Menu(color),
                    cx,
                )
                .aria_expanded(picker.open),
            )
        }
        root
    }
    /// Present the selected picker above its trigger.
    fn popup(&self, l: Plan, cx: &Context<Self>) -> gpui::Div {
        use eremite_gpui::menu::PickerAction;
        self.picker(l, self.color_menu, cx).popup(
            [l.width, l.height],
            |g| &mut g.cues,
            |g, event, cx| match event {
                PickerAction::Hover(i) if g.menu_active != Some(i) => {
                    g.menu_active = Some(i);
                    cx.notify()
                }
                PickerAction::Hover(_) => {}
                PickerAction::Select(i) => g.act(
                    if g.color_menu {
                        Action::Color(i)
                    } else {
                        Action::Choice(i)
                    },
                    cx,
                ),
                PickerAction::Close => {
                    g.open = false;
                    cx.notify()
                }
            },
            cx,
        )
    }
    /// Scrollbar origin, range and grip size.
    fn thumb(&self, l: Plan) -> (f32, f32, f32) {
        let h = l.list_h - 2. * self.d.inset();
        let (travel, thumb) =
            eremite_gpui::list::scroll_thumb(h, self.d.list_row(), self.defs.rows.len());
        (l.details + self.d.inset(), travel, thumb)
    }
    /// Arrange the scrolling list, divider and detail view.
    fn lists(&self, l: Plan, cx: &Context<Self>) -> gpui::Div {
        let d = self.d;
        let (left, top, width, h) = (l.b, l.details, l.col, l.list_h);
        let row = d.list_row();
        let pad = d.inset();
        let split = self.divider * width;
        let mut panel =
            self.paint
                .layer([left, top, width, h], d.list_radius() + pad, Finish::Group);
        let rows_w = split - 2. * pad;
        let list = eremite_gpui::list::SelectList {
            id: "row",
            bounds: [pad, pad, rows_w, h - 2. * pad],
            window_top: self.offset + top + pad,
            items: &self.defs.rows,
            selected: self.row,
            position: self.highlight.value,
            design: d,
            scroll: &self.list,
            paint: &self.paint,
            cues: &self.cues,
        }
        .render(
            |g| &mut g.list,
            |g| &mut g.cues,
            |g, i, cx| g.act(Action::Row(i), cx),
            cx,
        );
        panel = panel.child(list);
        let line = row;
        let inset = pad;
        let pad = d.pad();
        let mut p = panel;
        let path = place(split - inset, inset, 2. * inset, h - 2. * inset)
            .child(place(inset, 0., 1., h - 2. * inset).bg(rgba(0x88888833)))
            .cursor_col_resize()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|g, _, _, _| g.split = Some(g.divider)),
            );
        let name = self.defs.rows[self.row].clone();
        let disclosure = self.transitions.disclosure("list-detail", self.expanded);
        let angle = disclosure.angle();
        let anchor = split + pad;
        let toggle = place(anchor, inset, width - split - pad, line)
            .child(arrow_icon(d[Icon] / 2., line / 2., d[Icon], angle, d.ink()))
            .child(
                place(
                    d[Icon] + inset,
                    0.,
                    width - split - pad - d[Icon] - inset,
                    line,
                )
                .flex()
                .items_center()
                .child(name.clone()),
            );
        p = p.child(path).child(
            self.hit(toggle, "disclosure", name, Action::Expand, cx)
                .aria_expanded(self.expanded),
        );
        let inner_x = anchor + d[Icon] + inset;
        let area = place(
            inner_x,
            inset + line,
            (width - inner_x).max(0.),
            disclosure.height(3. * line),
        )
        .overflow_hidden();
        p.child(
            area.children(
                ["Leaf", "Branch", "Root"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, t)| {
                        place(0., line * i as f32, width, line)
                            .flex()
                            .items_center()
                            .child(t)
                    }),
            ),
        )
    }

    /// Show the foldable text and code examples.
    fn cards(&self, l: Plan, cx: &Context<Self>) -> gpui::Div {
        let mut group = widgets::group();
        let d = self.d;
        let h = d.outer();
        let gap = d.inset() * 2.;
        let mut top = l.details;
        let room = (l.list_h - 2. * h - gap).max(0.);
        for i in 0..2 {
            let fold = self.folds[i];
            let t = fold.fraction;
            let full = if i == 0 { room * 2. / 3. } else { room / 3. };
            let key = ("fold", i);
            let title = if i == 0 { "Morning light" } else { "Code" };
            let font = if i == 0 { d[Font] * 1.32 } else { d[Font] };
            let head =
                widgets::disclosure(d, [0., 0., l.col, h], title, font, t, self.cues.feel(key));
            let mut body = widgets::group().opacity(t);
            let left = d.pad() + d.inset();
            if i == 0 {
                for (j, s) in [
                    "A quiet afternoon",
                    "The last light of the day.",
                    "Aa  Bb  Cc    0 1 2 3 4 5 6 7 8 9",
                ]
                .into_iter()
                .enumerate()
                {
                    body = body.child(
                        text([left, full * j as f32 / 3., l.col - left, full / 3.], s)
                            .when(j == 0, |v| v.font_weight(d.weight()))
                            .when(j == 2, |v| {
                                v.text_color(rgb(d.muted())).text_size(px(d[Mono]))
                            }),
                    );
                }
            } else {
                body = body.child(
                    text([left, 0., l.col - left, full], "let opacity = 0.85")
                        .font_family(self.mono.clone())
                        .text_size(px(d[Mono]))
                        .text_color(rgb(d.muted())),
                )
            }
            let height = h + fold.height(full);
            group = group.child(
                self.paint
                    .layer([l.a, top, l.col, height], d.radius(h), Finish::List)
                    .child(
                        self.hit(head, key, title, Action::Card(i), cx)
                            .aria_expanded(self.cards[i]),
                    )
                    .child(fold.clip([0., h, l.col, full], body)),
            );
            top += height + gap;
        }
        group
    }
    /// Show the menu trigger and current choice.
    fn browse(&self, l: Plan, cx: &Context<Self>) -> gpui::Div {
        let d = self.d;
        let cfg = self.defs;
        let caption = self.tree.selected.map_or("Browse", |(a, i)| {
            cfg.studio.groups[a]
                .get(i)
                .unwrap_or(&cfg.studio.group_names[a])
                .as_str()
        });
        let w = l.col / 2.;
        let h = d.row();
        let r = [l.b + w, l.third, w, h];
        let body = at(r)
            .child(
                text([0., 0., w - d[Icon], h], caption.to_owned())
                    .justify_end()
                    .text_color(rgb(d.action_ink()))
                    .font_weight(d.weight()),
            )
            .child(arrow_icon(
                w - d[Icon] / 2.,
                h / 2.,
                d[Icon],
                self.tree.fade.value * std::f32::consts::FRAC_PI_2,
                d.action_ink(),
            ));
        widgets::group().child(
            self.hit(body, "browse", "Browse categories", Action::Browse, cx)
                .aria_expanded(self.tree.open),
        )
    }
    /// Bind the cascading menu to the sample categories.
    fn hierarchy(
        &mut self,
        l: Plan,
        viewport: [f32; 2],
        cx: &Context<Self>,
    ) -> gpui::Stateful<gpui::Div> {
        let data = &self.defs.studio;
        let width = l.col * 0.56;
        eremite_gpui::menu::CascadingMenu {
            id: "categories",
            labels: &data.group_names,
            children: &data.groups,
            position: [l.b + l.col - width, l.details],
            width,
            viewport,
            origin: [self.left, self.offset],
            design: self.d,
            paint: &self.paint,
        }
        .render(&mut self.tree, |g| &mut g.tree, |g| &mut g.cues, cx)
    }
    /// Display simulated progress and its playback controls.
    fn progress(&self, l: Plan, cx: &Context<Self>) -> gpui::Div {
        let d = self.d;
        let row = d.outer();
        let value = self.bar_progress.value.clamp(0., 1.);
        let p = place(0., 0., l.width, l.height).child(meter::progress(
            &self.paint,
            d,
            [l.a, l.meters, l.col, row],
            value,
            self.mono.clone(),
        ));
        let step = (l.col + d.gap()) / 3.;
        let width = step - d.gap();
        let top = l.meters + l.step;
        let label = if d.reduced {
            "Step"
        } else if self.running {
            "Pause"
        } else if self.progress >= 1. {
            "Replay"
        } else {
            "Play"
        };
        let btn = self
            .paint
            .face(
                [l.a, top, width, row],
                d.radius(row),
                Finish::Action,
                1.,
                self.cues.feel("advance"),
            )
            .flex()
            .items_center()
            .justify_center()
            .font_weight(d.weight())
            .text_color(rgb(d.control_ink()))
            .child(
                div()
                    .relative()
                    .top(px(d.press_offset(row, self.cues.values("advance").1)))
                    .child(label),
            );
        p.child(self.hit(btn, "advance", label, Action::Play, cx))
            .child(self.plain(
                [l.a + step, top, width, row],
                "Reset",
                "progress-reset",
                Action::SetProgress(0),
                cx,
            ))
            .child(self.plain(
                [l.a + step * 2., top, width, row],
                "Finish",
                "finish",
                Action::SetProgress(100),
                cx,
            ))
    }
    /// Arrange the four interactive data views.
    fn charts(&self, l: Plan, cx: &Context<Self>) -> gpui::Div {
        let d = self.d;
        let height = l.step + d.outer();
        let gap = d.gap() + d.pad();
        let span = (l.c + l.side_width - l.b + gap) / 4.;
        let width = span - gap;
        let x = l.b;
        let y = l.meters;
        let mut p = place(0., 0., l.width, l.height);
        for k in 0..4 {
            let x = x + span * k as f32;
            let key = ("plot", k);
            let (hot, press) = self.cues.values(key);
            let y = y - d.inset() * hot + d.inset() * press;
            let hc = height - d.row();
            p = p.child(meter::display(
                &self.paint,
                d,
                [x, y, width, hc],
                k,
                &self.defs.metrics,
                self.bar_progress.value.clamp(0., 1.),
                hot,
            ));
            p = p
                .child(
                    center(
                        x + width / 2.,
                        y + height - d.row() / 2.,
                        width,
                        d.row(),
                        self.defs.views[k].clone(),
                    )
                    .text_size(px(d[Mono]))
                    .text_color(rgb(blend(d.muted(), d.action_ink(), hot))),
                )
                .child(feedback(
                    place(x, y, width, height)
                        .id(key)
                        .aria_label(self.defs.views[k].clone()),
                    key,
                    |g| &mut g.cues,
                    cx,
                ))
        }
        p
    }
}
/// Choose dark or light text using relative luminance.
#[cfg(test)]
fn contrast(c: u32) -> u32 {
    let lin = |shift: usize| {
        let x = ((c >> shift) & 255) as f32 / 255.;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    let l = 0.2126 * lin(16) + 0.7152 * lin(8) + 0.0722 * lin(0);
    if (l + 0.05) / 0.05 > 1.05 / (l + 0.05) {
        0x141414
    } else {
        0xffffff
    }
}
impl Render for Gallery {
    /// Advance active transitions and draw a single page.
    fn render(&mut self, w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let u = &panel::config().studio;
        let now = Instant::now();
        let dt = now.saturating_duration_since(self.last).as_secs_f32();
        self.last = now;
        let panel = self.panel.read(cx);
        let mut d = panel.current.design;
        self.layout = panel.current.layout;
        let show = panel.shown;
        let highlight = match panel.target() {
            None => 0u8,
            Some(Example(SidePitch)) => 0b1000_0000,
            Some(Control(Rail | ThumbW | ThumbH | Toggle | Follow | Travel)) => 0b0010_0001,
            Some(Control(
                Branch | Grace | Intent | Glide | Fade | LinePad | ListCurve | SelectTint,
            )) => 0b1000_1100,
            Some(Example(Period)) => 0b0110_0000,
            Some(Control(WeightX | WeightY)) => 0b0000_0011,
            _ => 0xff,
        };
        d[Line] = d[Line].max(measured_line(w, self.ui.clone(), d[Font]) / d[Font]);
        let l = Plan::new(d, self.layout);
        let mut running = self.cues.advance(d, now);
        let focused = self.composer.field.read(cx).focus_handle(cx).is_focused(w);
        running |= self.composer.advance(d, dt, now, focused);
        for (i, s) in self.hints.iter_mut().enumerate() {
            running |= tick(d, s, f32::from(highlight & (1 << i) != 0), dt);
        }

        running |= tick(d, &mut self.night, f32::from(d.dark()), dt);
        running |= tick(d, &mut self.shape, f32::from(d.rounded), dt);
        d.dark_mix = self.night.value.clamp(0., 1.);
        if d.dark_mix != self.d.dark_mix {
            self.tones[0].1 = Some(d.with_theme(panel.initial.design.theme).accent());
        }
        d.shape_mix = self.shape.value.clamp(0., 1.);
        running |= tick(d, &mut self.enter, f32::from(show), dt);
        let visible = self.enter.value.clamp(0., 1.);
        let viewport = w.viewport_size();
        let pxw = viewport.width.as_f32();
        let pxh = viewport.height.as_f32();
        let sheet = (pxw - visible * u.width).max(0.);
        if panel.left != sheet && show {
            self.panel.update(cx, |p, _| p.left = sheet);
        }
        running |= self.pan[0].advance(
            (
                self.layout[OffsetX].min(0.),
                (l.width - sheet + self.layout[OffsetX]).max(0.),
            ),
            dt,
            d,
            now,
        );
        running |= self.pan[1].advance(
            (
                self.layout[OffsetY].min(0.),
                (l.height - pxh + self.layout[OffsetY]).max(0.),
            ),
            dt,
            d,
            now,
        );
        self.left = (sheet - l.width).max(0.) / 2. - self.pan[0].position() + self.layout[OffsetX];
        self.offset = -self.pan[1].position() + self.layout[OffsetY];
        running |= self.list.advance(
            (
                0.,
                (self.defs.rows.len() as f32 * d.list_row() - l.list_h + 2. * d.inset()).max(0.),
            ),
            dt,
            d,
            now,
        );
        running |= self.tree.advance(d, now, dt);
        self.transitions.begin(d, now);
        self.folds =
            std::array::from_fn(|i| self.transitions.disclosure(("card", i), self.cards[i]));
        let wake = self
            .tree
            .wake_up()
            .into_iter()
            .chain(self.list.wake_up())
            .min();
        if let Some(until) = wake
            && self.timer.is_none_or(|t| t > until)
        {
            self.timer = Some(until);
            let wait = cx
                .background_executor()
                .timer(until.saturating_duration_since(now));
            cx.spawn(async move |entity, cx| {
                wait.await;
                let _ = entity.update(cx, |g, cx| {
                    if g.timer == Some(until) {
                        g.timer = None;
                        cx.notify()
                    }
                });
            })
            .detach();
        }
        self.d = d;
        if d.reduced {
            self.running = false;
        }
        self.sidebar.design = d;
        self.sidebar.start = l.side_center(0);
        self.sidebar.step = l.pitch;
        self.sidebar.update(now);
        running |= self.sidebar.moving();
        running |= self.fade.reveal(self.open, d, dt);
        let menu_index = self
            .menu_active
            .unwrap_or_else(|| self.selection(self.color_menu, cx));
        running |= self.menu_hover.follow_menu(menu_index as f32, d, dt);
        let mut next = |a: &mut Spring, v: f32| running |= tick(d, a, v, dt);
        next(&mut self.highlight, self.row as f32);
        next(&mut self.check_anim, f32::from(self.check));
        next(&mut self.pin, f32::from(self.pinned));
        for (i, f) in self.inputs.iter().enumerate() {
            next(
                &mut self.field_focus[i],
                f32::from(f.read(cx).focus_handle(cx).is_focused(w)),
            )
        }
        if self.running {
            self.progress = (self.progress + dt / self.layout[Period]).min(1.);
            if self.progress >= 1. {
                self.running = false
            }
        }
        if self.running && !d.reduced {
            self.bar_progress = Spring::at(self.progress);
        } else {
            next(&mut self.bar_progress, self.progress);
        }
        running |= self.running;
        for (i, t) in self.tracks.iter_mut().enumerate() {
            t.design = d;
            (t.start, t.step) = l.track(d, i);
            t.update(now);
            running |= t.moving();
        }
        if running && w.is_visible() {
            w.request_animation_frame()
        }
        self.paint.begin(d);
        let mut page = place(self.left, self.offset, l.width, l.height)
            .text_size(px(d[Font]))
            .line_height(px(d[Line] * d[Font]))
            .text_color(rgb(d.ink()))
            .child(self.strip(l, NAV, cx))
            .child(self.controls(l, cx))
            .child(self.buttons(l, cx))
            .child(self.fields(l, cx))
            .child(self.pickers(l, cx))
            .child(self.lists(l, cx))
            .child(self.browse(l, cx))
            .child(self.cards(l, cx))
            .child(self.sidebar_view(l, cx))
            .child(self.progress(l, cx))
            .child(self.charts(l, cx))
            .child(self.composer_view(l).bar(cx));
        for (i, label) in self.defs.tabs.iter().enumerate() {
            let (x, y) = l.target(i);
            let strength = self.hints[i].value.clamp(0., 1.);
            page = page.child(
                text([x, y, l.col, d.row()], label.clone())
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_size(px(d[Font] + 1.))
                    .text_color(rgb(blend(d.ink(), d.action_ink(), strength))),
            );
        }
        if self.open || self.fade.value > 0. {
            page = page.child(self.popup(l, cx))
        }
        if self.tree.open || self.tree.fade.value > 0. {
            page = page.child(self.hierarchy(l, [sheet.min(pxw), pxh], cx));
        }
        if self.composer.present() {
            page = page.child(self.composer_view(l).popover(cx))
        }
        self.paint.end(w);
        self.transitions.end(w);
        let mut root = div()
            .id("sheet")
            .relative()
            .size_full()
            .bg(rgb(d.paper()))
            .track_focus(&self.focus)
            .font_family(self.ui.clone())
            .text_size(px(u.font))
            .line_height(px(u.line))
            .on_action(|_: &Exit, w, _| w.remove_window())
            .on_action(|_: &Next, w, cx| w.focus_next(cx))
            .on_action(|_: &Previous, w, cx| w.focus_prev(cx))
            .capture_key_down(cx.listener(|g, e: &KeyDownEvent, _, cx| {
                if g.tree.open {
                    g.tree.key(&e.keystroke.key);
                    cx.stop_propagation();
                    cx.notify()
                }
            }))
            .on_key_down(cx.listener(|g, e: &KeyDownEvent, _, cx| {
                if e.keystroke.key == "escape" {
                    g.cancel();
                    cx.notify()
                }
                if e.keystroke.key == "i"
                    && (e.keystroke.modifiers.platform || e.keystroke.modifiers.control)
                {
                    g.act(Action::Reveal, cx)
                }
            }))
            .on_mouse_move(cx.listener(|g, e: &MouseMoveEvent, _, cx| {
                g.tree.pointer = e.position.x.as_f32();
                if e.pressed_button == Some(MouseButton::Left) {
                    g.drag(e.position.x.as_f32(), e.position.y.as_f32(), false, cx)
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|g, e: &MouseUpEvent, _, cx| {
                    g.drag(e.position.x.as_f32(), e.position.y.as_f32(), true, cx)
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|g, e: &MouseUpEvent, w, cx| {
                    // An occluding menu hides the sheet's hitbox even inside the window.
                    // Only a release beyond the viewport cancels the entire interaction.
                    if Bounds::new(point(px(0.), px(0.)), w.viewport_size()).contains(&e.position) {
                        return;
                    }
                    g.cancel();
                    g.panel.update(cx, |p, cx| p.abort(cx));
                    cx.notify()
                }),
            )
            .child(
                place(0., 0., sheet, pxh)
                    .id("sheet-scroll")
                    .overflow_hidden()
                    .child(page)
                    .on_scroll(cx.listener(|g, e: &ScrollEvent, _, cx| {
                        let delta = e.delta.pixel_delta(px(g.d.row()));
                        let pixel = matches!(e.delta, gpui::ScrollDelta::Pixels(_));
                        if e.modifiers.shift {
                            g.pan[0].bump(-delta.y.as_f32() - delta.x.as_f32(), pixel, g.d)
                        } else {
                            g.pan[0].bump(-delta.x.as_f32(), pixel, g.d);
                            g.pan[1].bump(-delta.y.as_f32(), pixel, g.d)
                        }
                        cx.notify()
                    })),
            );
        if visible > 0. || show {
            root = root.child(
                place(sheet, 0., u.width, u.height)
                    .opacity(visible)
                    .child(self.panel.clone()),
            );
        }
        if visible < 1. && !show {
            root = root.child(
                self.hit(
                    widgets::text_action(
                        [
                            pxw - u.margin_sheet * 2. - 48.,
                            u.margin_sheet - d.row() / 2.,
                            96.,
                            d.row(),
                        ],
                        "Finish",
                        d,
                        self.cues.values("show-panel"),
                    )
                    .opacity(1. - visible),
                    "show-panel",
                    "Show inspector",
                    Action::Reveal,
                    cx,
                ),
            )
        }
        self.draw_us = now.elapsed().as_secs_f64() * 1e6;
        root
    }
}
/// Message bar state.
#[path = "composer.rs"]
pub(crate) mod composer;
/// In-process checks for gallery interactions.
#[path = "replay.rs"]
mod replay;
/// Sidebar selection track.
#[path = "sidebar.rs"]
mod sidebar;
use replay::exercise;
/// Open one local component window.
pub(super) fn launch(design: Design, flags: Flags) {
    let smoke = flags.contains("--gallery-smoke") || flags.contains("--theme-check");
    let activate = !smoke || flags.contains("--active-wheel") || flags.contains("--foreground");
    let wheel = flags.contains("--wheel");
    gpui_platform::application()
        .with_quit_mode(QuitMode::LastWindowClosed)
        .run(move |cx| {
            cx.bind_keys([
                KeyBinding::new("cmd-q", Exit, None),
                KeyBinding::new("ctrl-q", Exit, None),
                KeyBinding::new("cmd-w", Exit, None),
                KeyBinding::new("ctrl-w", Exit, None),
                KeyBinding::new("tab", Next, None),
                KeyBinding::new("shift-tab", Previous, None),
            ]);
            let b = Bounds::centered(
                None,
                size(
                    px(panel::config().studio.preview + panel::config().studio.width),
                    px(panel::config().studio.height),
                ),
                cx,
            );
            let opening = cx.open_window(
                WindowOptions {
                    titlebar: Some(TitlebarOptions {
                        title: Some("Eremite — GPUI components".into()),
                        ..Default::default()
                    }),
                    // Scripted events go directly to the test window. Leave the
                    // focused application alone while the replay is in progress.
                    focus: activate,
                    window_bounds: Some(WindowBounds::Windowed(b)),
                    is_resizable: false,
                    ..Default::default()
                },
                move |w, cx| {
                    let v = cx.new(|cx| Gallery::new(design, flags, w, cx));
                    if smoke {
                        let e = v.clone();
                        if wheel {
                            w.on_next_frame(move |w, cx| {
                                replay::wheel_test(e, Default::default(), w, cx)
                            });
                        } else {
                            w.on_next_frame(move |w, cx| exercise(e, 0, Instant::now(), w, cx));
                        }
                    }
                    if activate {
                        cx.activate(true);
                    }
                    v
                },
            );
            cx.spawn(async move |cx| {
                if let Err(e) = opening.await {
                    eprintln!("GPUI could not open: {e}");
                    cx.update(|cx| cx.quit());
                }
            })
            .detach();
        });
}

/// Checks for sheet tests.
#[cfg(test)]
mod sheet_tests {
    use super::*;
    /// Confirm has contrasting ink.
    #[test]
    fn confirm_has_contrasting_ink() {
        let neutral = Design::default().accent();
        assert_eq!(contrast(neutral), 0xffffff, "graphite confirm label");
        assert_eq!(contrast(0xffd500), 0x141414, "yellow needs dark text");
    }
}

/// Checks for layout tests.
#[cfg(test)]
mod layout_tests {
    use super::*;
    /// Samples fit at default size and expand without overlapping.
    #[test]
    fn samples_fit_at_default_size_and_expand_without_overlapping() {
        let u = &panel::config().studio;
        let mut settings = panel::Settings::new(Design::default());
        let l = Plan::new(settings.design, settings.layout);
        assert!(
            l.height <= u.height && l.width <= u.preview,
            "{:?}",
            (l.width, l.height)
        );
        for mode in 0..3 {
            for n in &panel::config().knobs {
                settings[n.key] = match mode {
                    0 => n.min,
                    1 => n.max,
                    _ => n.value,
                }
            }
            let d = settings.design;
            let l = Plan::new(d, settings.layout);
            assert!(l.details + l.list_h <= l.bottom);
            assert!(l.c + l.side_width <= l.width && l.b + l.col < l.c && l.a + l.col < l.b);
            assert!(l.controls + 2. * l.step + d.outer() <= l.second);
            assert!(l.controls + l.side_height <= l.bottom);
            assert!(l.meters + l.step + d.outer() <= l.height);
            for k in 0..4 {
                assert!(l.track(d, k).1 > 0.)
            }
        }
    }
    /// Shared track shape respects insets on both strips.
    #[test]
    fn shared_track_shape_respects_insets_on_both_strips() {
        let d = Design::default();
        let l = Plan::new(d, panel::Settings::new(d).layout);
        for (channel, r, count) in [(NAV, l.nav, 8.), (SEG, l.segment(d), 3.)] {
            let (first, step) = l.track(d, channel);
            assert!((first - step / 2. - r[0] - d.inset()).abs() < 0.001);
            assert!((first + (count - 0.5) * step + d.inset() - r[0] - r[2]).abs() < 0.001);
        }
    }
}
